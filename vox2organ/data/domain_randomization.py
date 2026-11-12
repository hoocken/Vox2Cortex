import random
from typing import List, Tuple
import numpy as np
import torch
from torch import Tensor
from torch.distributions import Gamma
from torchvision import transforms
from torchvision.transforms import functional

def uniform_sample(size: int, min: int, max: int) -> Tensor:
    return torch.rand(size) * (max - min) + min
    
class ComposeTransform:
    """Transform class that combines multiple other transforms into one"""
    def __init__(self, transforms):
        """
        :param transforms: transforms to be combined
        """
        self.transforms = transforms

    def __call__(self, images, seg):
        for transform in self.transforms:
            images, seg = transform(images, seg)
        return images, seg

class GMMSampling:
    def __init__(self, mean_range=(25, 200), smoothing_range=(0.5, 1.2), kernel_size=5, std_range=(0, 5)):
        """
        Parameters:
            means: List of means where means[k] is the mean of label k 
        """
        self.mean_range = mean_range

        self.smoothing_range = smoothing_range 
        self.kernel_size = kernel_size

        self.std_range = std_range


    def __call__(self, seg: Tensor, labels: List):
        """
        Parameters:
            seg: Labelmap (H, W, D) or (N, H, W, D)
            labels: List of all labels
        """
        if len(seg.shape) == 3:
            seg = seg.unsqueeze(0)

        seg = seg.to(dtype=torch.long)
        labels_map = { int(k): v for v, k in enumerate(labels)}
        means = uniform_sample(len(labels), *self.mean_range) # Sample from U(min, max)
        # TODO: Enforce contrast diff of 10 between labels
        result = means[seg.apply_(labels_map.get)] # I(i) = mu_(L(i))
        
        smoothing = uniform_sample(1, self.smoothing_range[0], self.smoothing_range[1]).item() # Sample from U(min, max)
        result = functional.gaussian_blur(result, self.kernel_size, smoothing) # Smoothing 

        sigma_min = uniform_sample(1, *self.std_range).item()
        sigma_k = uniform_sample(len(labels), sigma_min, sigma_min + 5)
        sigma_map = sigma_k[seg]

        result = torch.clamp(torch.normal(mean=result, std=sigma_map), min=0)
        return result.unsqueeze(1) # (N, C, H, W, D)

class GammaTransform:
    """
    Implemented according to torchio, which raises the values to the power of gamma.
    """
    def __init__(self, gamma_concentration=0.5, gamma_rate=0.5, gamma_range=(0.5, 2)):
        self.gamma_concentration = gamma_concentration
        self.gamma_rate = gamma_rate
        self.gamma_range = gamma_range

        self.gamma_dist = Gamma(concentration=torch.tensor([self.gamma_concentration]), rate=torch.tensor([self.gamma_rate]))

    def __call__(self, image):
        """
        Parameters:
            image: Shpae (N, C, H, W, D)
        """
        g = self.gamma_dist.sample()
        gamma = torch.clamp(g, *self.gamma_range)
        return torch.pow(image, gamma)

class BiasField:
    def __init__(self, scaling_range=(0.01, 0.04), bias_mean=0, bias_var=0.6):
        self.scaling_range = scaling_range
        self.bias_mean = bias_mean
        self.bias_var = bias_var

    def __call__(self, image):
        """
        Parameters:
            image: Tensor of shape (N, C, H, W, D)
        """
        s = uniform_sample(1, *self.scaling_range).item()
        bias_field = torch.normal(mean=self.bias_mean, std=self.bias_var ** 0.5, size=(*image.shape[:-3], int(s * image.shape[-3]), int(s * image.shape[-2]), int(s * image.shape[-1])))
        upsample = torch.nn.functional.interpolate(bias_field, size=image.shape[-3:], mode='trilinear')
        return torch.exp(upsample) * image
        








