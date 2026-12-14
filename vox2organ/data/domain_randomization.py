from typing import List, TypedDict
import torch
from torch import Tensor
from torch.distributions import Gamma
from torchvision.transforms import functional
from pytorch3d.structures import Meshes, Pointclouds
from tqdm import tqdm
import trimesh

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
    def __init__(self, mean_range=(25, 200), smoothing_range=(0.5, 1.2), kernel_size=5, std_range=(0, 5), **kwargs):
        """
        Parameters:
            means: List of means where means[k] is the mean of label k 
        """
        self.mean_range = mean_range

        self.smoothing_range = smoothing_range 
        self.kernel_size = kernel_size

        self.std_range = std_range


    def __call__(self, seg: Tensor, labels: List, matter_map: MatterInfo):
        """
        Samples intensities conditioned on the labels. A contrast difference of 10
        is enforced between white matter, gray matter, and cerebrospinal fluid. The 
        mapping from each brain matter to the labels are probided from matter_map.

        Parameters:
            seg: Labelmap (H, W, D) or (N, H, W, D)
            labels: List of all labels
            matter_map: A dictionary mapping 'wm', 'gm', and 'csf' to the labels.
        """
        if len(seg.shape) == 3:
            seg = seg.unsqueeze(0)

        device = seg.device

        seg = seg.to(dtype=torch.long)
        labels = torch.tensor(labels, dtype=torch.long, device=device)

        while True:
            m = uniform_sample(len(labels), *self.mean_range).to(device) # Sample from U(min, max)
            means = torch.zeros(max(labels) + 1, device=device)
            means[labels] = m

            # Enforce contrast diff of 10 between WM, GM, and CSF
            def get_matter_mean(key: str):
                return means[[i for i in matter_map[key]]]
            
            wm_mean = get_matter_mean('wm')
            gm_mean = get_matter_mean('gm')
            csf_mean = get_matter_mean('csf')

            if (
                torch.any(torch.abs(wm_mean - gm_mean) >= 10) and
                torch.any(torch.abs(wm_mean - csf_mean) >= 10) and
                torch.any(torch.abs(gm_mean - csf_mean) >= 10)
            ):
                break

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
    def __init__(self, **kwargs):
        """
        Compose transformations from labelmaps to generate new data. First, it takes in a labelmap
        and does GMM sampling of the intensities. A contrast difference of 10 is enforced between the
        white matter, gray matter, and cerebrospinal fluid. Afterwards, a gamma transformation and a
        varying bias field is applied. Lastly, the intensities are normalized to be [0, 1]
        """
        self.compose = ComposeTransform([
            GMMSampling(**kwargs),
            GammaTransform(**kwargs),
            BiasField(**kwargs),
        ])
        self.matter_map: MatterInfo = kwargs.get('matter_map', {})

    def generate_data(self, label: Tensor, device: torch.device):
        label = label.to(device)
        image = self.compose(label, torch.unique(label).tolist(), self.matter_map)
        image = normalize(image) # Normalize to [0, 1]
        
        return image


class DomainRandomizationMesh:
    def __init__(self):
        pass

    def generate_masks(self, shape, mesh_list, device):
        H, W, D = shape

        print(H, W, D)

        h_coords = torch.arange(H, device=device) + 0.5
        w_coords = torch.arange(W, device=device) + 0.5
        d_coords = torch.arange(D, device=device) + 0.5

        h_grid, w_grid, d_grid = torch.meshgrid(h_coords, w_coords, d_coords)

        voxel_centers = torch.stack([h_grid, w_grid, d_grid], dim=-1).reshape(-1, 3)

        pcd = Pointclouds(points=[voxel_centers])

        print(mesh_list)
        for meshes in mesh_list:
            for (v, f) in tqdm(zip(meshes.verts_list(), meshes.faces_list())):
                unnorm_v, faces = unnormalize_vertices(v, shape, f)
                mesh = Meshes([unnorm_v.to(device)], [faces.to(device)])
                # Compute distance
                voxel_dist = _point_mesh_face_distance_unidirectional(
                    pcd, mesh
                )

                print(voxel_dist)


                mesh = trimesh.Trimesh(vertices=unnorm_v.cpu().numpy(), faces=faces.cpu().numpy())
                inside_np = mesh.contains(voxel_centers.cpu().numpy())
                inside_torch = torch.from_numpy(inside_np).to(device)
                print(torch.unique(inside_torch))
                voxel_dist = torch.where(inside_torch, -voxel_dist, voxel_dist)
                print(voxel_dist)