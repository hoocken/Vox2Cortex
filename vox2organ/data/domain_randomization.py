from collections import defaultdict
import os
from pathlib import Path
from typing import List, Sequence, Tuple, TypedDict
import kaolin
import numpy as np
import torch
from torch import Tensor
from torch.distributions import Gamma
from torchvision.transforms import functional
from pytorch3d.structures import Meshes, Pointclouds
from tqdm import tqdm

from utils.cortical_thickness import _point_mesh_face_distance_unidirectional
from utils.coordinate_transform import unnormalize_vertices

MatterInfo = TypedDict('NameInfo', {'wm': List[int], 'gm': List[int], 'csf': List[int]})

def uniform_sample(size: int, min: int, max: int) -> Tensor:
    return torch.rand(size) * (max - min) + min

def normalize(image: Tensor):
    """
    Normalize image to [0, 1]

    Parameters:
        image: Tensor of shape (N, C, H, W, D)
    """
    reduce_dim = [-1, -2, -3]
    min = torch.amin(image, dim=reduce_dim, keepdim=True)
    max = torch.amax(image, dim=reduce_dim, keepdim=True)
    return (image - min) / (max - min)

    
class ComposeTransform:
    """Transform class that combines multiple other transforms into one"""
    def __init__(self, transforms):
        """
        :param transforms: transforms to be combined
        """
        self.transforms = transforms

    def __call__(self, *args):
        result = args
        for transform in self.transforms:
            if torch.is_tensor(result):
                result = transform(result)
            else:
                result = transform(*result)

        return result

class GMMSampling:
    def __init__(self, mean_range=(25, 200), label_constraint=10, smoothing_range=(0.5, 1.2), kernel_size=5, std_range=(0, 5), dist_range=(0.0, 1.0), **kwargs):
        """
        Parameters:
            means: List of means where means[k] is the mean of label k 
        """
        self.mean_range = mean_range
        self.label_constraint = label_constraint

        self.smoothing_range = smoothing_range 
        self.kernel_size = kernel_size

        self.std_range = std_range
        self.dist_range = dist_range

    def __call__(self, seg: Tensor, labels: List, matter_map: MatterInfo, distances: Tensor = None, ignored_indices: Tensor = None):
        """
        Samples intensities conditioned on the labels. A contrast difference of 10
        is enforced between white matter, gray matter, and cerebrospinal fluid. The 
        mapping from each brain matter to the labels are probided from matter_map.

        Parameters:
            seg: Labelmap (H, W, D) or (N, H, W, D)
            labels: List of all labels
            matter_map: A dictionary mapping 'wm', 'gm', and 'csf' to the labels.
            distances: Tensor of shape (N, 4, H, W, D) where the GM takes the first two channels, and WM 
                takes the other. In GM, 0 is LH and 1 is RH. The same applies to WM.
        """
        if not distances is None:
            weights = 1 - ((torch.clip(distances, *self.dist_range) - self.dist_range[0])/(self.dist_range[1] - self.dist_range[0]))
            weights[:, ignored_indices] = 0

        if len(seg.shape) == 3:
            seg = seg.unsqueeze(0)

        device = seg.device

        seg = seg.to(dtype=torch.long)
        labels = torch.tensor(labels, dtype=torch.long, device=device)

        def get_matter_mean(key: str):
            return means[[i for i in matter_map[key]]]
        
        while True:
            m = uniform_sample(len(labels), *self.mean_range).to(device) # Sample from U(min, max)
            means = torch.zeros(max(labels) + 1, device=device)
            means[labels] = m

            # Enforce contrast diff of at least `self.label_constraint` between WM, GM, and CSF
            wm_mean = get_matter_mean('wm')
            gm_mean = get_matter_mean('gm')
            csf_mean = get_matter_mean('csf')

            if (
                torch.all(torch.abs(wm_mean - gm_mean) >= self.label_constraint) and
                torch.all(torch.abs(wm_mean - csf_mean) >= self.label_constraint) and
                torch.all(torch.abs(gm_mean - csf_mean) >= self.label_constraint)
            ):
                break

        if not distances is None:
            result = get_matter_mean('csf').expand(seg.shape)

            # Paint GM first
            gm_weights = weights[:, :2]
            result = torch.sum(result[:, None] * (1 - gm_weights) + gm_weights * get_matter_mean('gm')[None, :, None, None, None], dim=1)

            # Paint WM on GM
            wm_weights = weights[:, 2:]
            result = torch.sum(result[:, None] * (1 - wm_weights) + wm_weights * get_matter_mean('wm')[None, :, None, None, None], dim=1)

            # Assemble everything
            matter_indices = matter_map['gm'] + matter_map['wm']
            ignored_mask_indices = [matter_indices[i] for i in torch.unique(ignored_indices)]
            mask = torch.isin(seg, torch.tensor([i for l in matter_map.values() for i in l if not i in ignored_mask_indices], device=device), invert=True) # Get all segs not CSF, WM, or GM
            result[mask] = means[seg][mask]
        else:
            result = means[seg] # I(i) = mu_(L(i))
        
        smoothing = uniform_sample(1, self.smoothing_range[0], self.smoothing_range[1]).item() # Sample from U(min, max)
        result = functional.gaussian_blur(result, self.kernel_size, smoothing).to(device) # Smoothing 

        sigma_min = uniform_sample(1, *self.std_range).item()
        s = uniform_sample(len(labels), sigma_min, sigma_min + 5).to(device)
        sigma_k = torch.zeros(max(labels) + 1, device=device)
        sigma_k[labels] = s
        sigma_map = sigma_k[seg]

        result = torch.clamp(torch.normal(mean=result, std=sigma_map).to(device), min=0)
        result = result.unsqueeze(1) # (N, C, H, W, D)
        return result

class GammaTransform:
    def __init__(self, gamma_concentration=0.5, gamma_rate=0.5, gamma_range=(0.5, 2), **kwargs):
        """
        Implemented according to torchio, which raises the values to the power of gamma.
        """
        self.gamma_concentration = gamma_concentration
        self.gamma_rate = gamma_rate
        self.gamma_range = gamma_range

        self.gamma_dist = Gamma(concentration=torch.tensor([self.gamma_concentration]), rate=torch.tensor([self.gamma_rate]))

    def __call__(self, image):
        """
        Parameters:
            image: Shpae (N, C, H, W, D)
        """
        device = image.device
        g = self.gamma_dist.sample().to(device)
        # TODO: Make g sample n times to have different batches?
        gamma = torch.clamp(g, *self.gamma_range)
        return torch.pow(image, gamma)

class BiasField:
    def __init__(self, scaling_range=(0.01, 0.04), bias_mean=0, bias_var=0.6, min_size=4, **kwargs):
        """
        Add a varying bias field to the intensities
        """
        self.scaling_range = scaling_range
        self.bias_mean = bias_mean
        self.bias_var = bias_var
        self.min_size = min_size

    def __call__(self, image):
        """
        Parameters:
            image: Tensor of shape (N, C, H, W, D)
        """
        device = image.device
        s = uniform_sample(1, *self.scaling_range).item()

        scaled_size = [max(int(s * image.shape[i]), self.min_size) for i in range(-3, 0)]

        bias_field = torch.normal(mean=self.bias_mean, std=self.bias_var ** 0.5, size=(*image.shape[:-3], *scaled_size)).to(device)
        upsample = torch.nn.functional.interpolate(bias_field, size=image.shape[-3:], mode='trilinear')
        return torch.exp(upsample) * image


class DomainRandomization:
    def __init__(self, from_mesh: bool = False, seg_mesh_path: str = None, force_sdf: bool = False, use_vox_mesh: bool = False, **kwargs):
        """
        Compose transformations from labelmaps to generate new data. First, it takes in a labelmap
        and does GMM sampling of the intensities. A contrast difference of 10 is enforced between the
        white matter, gray matter, and cerebrospinal fluid. Afterwards, a gamma transformation and a
        varying bias field is applied. Lastly, the intensities are normalized to be [0, 1]
        """
        self.from_mesh = from_mesh
        self.seg_mesh_path = seg_mesh_path
        self.force_sdf = force_sdf
        self.use_vox_mesh = use_vox_mesh

        self.mesh_cache = defaultdict(None)
        self.mesh_name_key = defaultdict(None)
        self.compose = ComposeTransform([
            GMMSampling(**kwargs),
            GammaTransform(**kwargs),
            BiasField(**kwargs),
        ])
        self.matter_map: MatterInfo = kwargs.get('matter_map', {})

    def _load_sdfs(self, label: Tensor, device: torch.device, ids: List[str]):
        """
        Loads SDFs from saved files according to `ids` to the shape of `label`.
        
        Parameters:
            label: Tensor of shape (N, H, W, D)
            device: Torch device
            ids: Mesh IDs to load

        Returns:
            distances: Tensor of shape (N, 4, H, W, D) with channel 0, 1, 2, 3 
                being `lh_pial`, `lh_wm`, `rh_pial`, `rh_wm` respectively
            ignored_indices: List of indices where the channel is not used.
        """
        distances = torch.zeros((label.shape[0], 4, *label.shape[-3:]), device=device)
        ignored_indices = None
        for i, id in enumerate(ids):
            if not id in self.mesh_cache:
                mesh_sdf_loaded = np.load(Path(self.seg_mesh_path) / (id + '.npz'))
                self.mesh_cache[id] = { k: mesh_sdf_loaded[k] for k in mesh_sdf_loaded.files }

            if ignored_indices is None:
                ignored_indices = list(range(4))

            for k in self.mesh_cache[id]:
                is_pial = 'pial' in k
                is_lh = 'lh' in k
                index = (0 if is_pial else 2) + (0 if is_lh else 1)

                if ignored_indices is not None and index in ignored_indices:
                    ignored_indices.remove(index)
                
                distances[i][index] = torch.from_numpy(self.mesh_cache[id][k]).to(device)

        return distances, ignored_indices

    def generate_data(self, label: Tensor, device: torch.device, ids: List[str]):
        distances = None
        ignored_indices = None

        if self.from_mesh:
            distances, ignored_indices = self._load_sdfs(label, device, ids)
            ignored_indices = torch.tensor(ignored_indices)

        label = label.to(device)
        image = self.compose(label, torch.unique(label).tolist(), self.matter_map, distances, ignored_indices)
        image = normalize(image) # Normalize to [0, 1]
        
        return image

    def generate_vox_mesh_from_sdf(self, label: Tensor, device: torch.device, ids: List[str]):
        """
        Parameters:
            label: Tensor of shape (N, H, W, D)
        """ 
        distances, ignored_indices = self._load_sdfs(label, device, ids)
        vox_mesh = torch.zeros_like(label, device=device)

        mask_index = 0

        for i in range(4):
            if i in ignored_indices:
                continue

            mask_index += 1
            vox_mesh[distances[:, i] <= 0] = mask_index

        return vox_mesh

    def generate_sdf(
        self,
        shape: Tuple[int], 
        mesh_list: List[Meshes],
        name_list: List[str],
        all_ids: Sequence, 
        device: torch.device
    ):
        """
        Generate SDF for voxels from each mesh according to shape and mesh in mesh_list.
        This function calculates the SDF for each point centered on each voxel towards the mesh.
        """
        if self.seg_mesh_path is None or not self.from_mesh:
            return

        save_path = Path(self.seg_mesh_path)
        save_path.mkdir(exist_ok=True)

        H, W, D = shape
        
        h_coords = torch.arange(H, device=device)
        w_coords = torch.arange(W, device=device)
        d_coords = torch.arange(D, device=device)

        h_grid, w_grid, d_grid = torch.meshgrid(h_coords, w_coords, d_coords)

        voxel_coords = torch.stack([h_grid, w_grid, d_grid], dim=-1).reshape(-1, 3)
        voxel_centers = voxel_coords + 0.5
        voxel_coords = voxel_coords.to(dtype=torch.long)

        pcd = Pointclouds(points=[voxel_centers])
        for id, meshes in tqdm(zip(all_ids, mesh_list), desc="Creating SDFs...", total=len(all_ids)):
            if (save_path / (id + '.npz')).is_file() and not self.force_sdf:
                continue

            weight_dict = {}
            for (name, v, f) in zip(name_list, meshes.verts_list(), meshes.faces_list()):
                unnorm_v, faces = unnormalize_vertices(v, shape, f)
                mesh = Meshes([unnorm_v.to(device)], [faces.to(device)])

                # Compute distance
                voxel_dist = _point_mesh_face_distance_unidirectional(
                    pcd, mesh
                )

                # Compute insides
                inside = kaolin.ops.mesh.check_sign(
                    mesh.verts_padded(), mesh.faces_packed(), voxel_centers.unsqueeze(0)
                ).squeeze(0)

                sdf = torch.where(inside, -voxel_dist, voxel_dist)
                weight_dict[name] = sdf.reshape(shape).cpu().numpy()

            np.savez(save_path / id, **weight_dict)