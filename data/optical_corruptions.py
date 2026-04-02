from __future__ import annotations

import math
import random
from typing import Callable, Dict, Optional

import torch
import torch.nn.functional as F
import torchvision.transforms as T


def _gaussian_kernel(kernel_size: int, sigma: float, device: torch.device) -> torch.Tensor:
    coords = torch.arange(kernel_size, device=device) - kernel_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    kernel_1d = g / g.sum()
    kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
    return kernel_2d / kernel_2d.sum()


def _apply_kernel(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    if x.dim() != 3:
        raise ValueError("Expected tensor image with shape [C, H, W].")
    channels = x.shape[0]
    weight = kernel.expand(channels, 1, kernel.shape[0], kernel.shape[1])
    padding = kernel.shape[-1] // 2
    out = F.conv2d(x.unsqueeze(0), weight, padding=padding, groups=channels)
    return out.squeeze(0)


def make_defocus_psf(kernel_size: int, strength: float, device: torch.device) -> torch.Tensor:
    coords = torch.linspace(-1.0, 1.0, steps=kernel_size, device=device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    rr = torch.sqrt(xx**2 + yy**2)
    pupil = (rr <= 1.0).float()
    z20 = math.sqrt(3.0) * (2.0 * rr**2 - 1.0)
    phase = strength * math.pi * z20 * pupil
    field = pupil * torch.exp(1j * phase)
    psf = torch.fft.fftshift(torch.fft.fft2(field))
    psf = torch.abs(psf) ** 2
    psf = psf / (psf.sum() + 1e-8)
    return psf.real.float()


class AddGaussianNoise:
    def __init__(self, std: float):
        self.std = std

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x + torch.randn_like(x) * self.std).clamp(0.0, 1.0)


class TensorGaussianBlur:
    def __init__(self, sigma: float, kernel_size: Optional[int] = None):
        self.sigma = sigma
        self.kernel_size = kernel_size or int(max(3, 2 * round(3 * sigma) + 1))
        if self.kernel_size % 2 == 0:
            self.kernel_size += 1

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        kernel = _gaussian_kernel(self.kernel_size, self.sigma, x.device).unsqueeze(0).unsqueeze(0)
        return _apply_kernel(x, kernel)


class TensorDefocusBlur:
    def __init__(self, strength: float, kernel_size: int = 15):
        self.strength = strength
        self.kernel_size = kernel_size

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        kernel = make_defocus_psf(self.kernel_size, self.strength, x.device).unsqueeze(0).unsqueeze(0)
        return _apply_kernel(x, kernel)


class RandomOpticsAugment:
    def __init__(self, probability: float = 0.35):
        self.probability = probability
        self.choices = [
            lambda: TensorGaussianBlur(sigma=random.uniform(0.45, 1.0)),
            lambda: TensorDefocusBlur(
                strength=random.uniform(0.35, 1.2),
                kernel_size=random.choice([9, 11, 13, 15]),
            ),
            lambda: AddGaussianNoise(std=random.uniform(0.015, 0.06)),
        ]

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.probability:
            return x
        op = random.choice(self.choices)()
        return op(x)


def corruption_from_name(name: str, severity: int) -> Callable[[torch.Tensor], torch.Tensor]:
    severity = int(severity)
    if name == "gaussian_blur":
        sigma_map = {1: 0.4, 2: 0.7, 3: 1.0, 4: 1.3, 5: 1.6}
        return TensorGaussianBlur(sigma=sigma_map.get(severity, 1.0))
    if name == "defocus_blur":
        strength_map = {1: 0.35, 2: 0.6, 3: 0.85, 4: 1.1, 5: 1.35}
        kernel_map = {1: 9, 2: 11, 3: 13, 4: 15, 5: 17}
        return TensorDefocusBlur(
            strength=strength_map.get(severity, 0.85),
            kernel_size=kernel_map.get(severity, 13),
        )
    if name == "gaussian_noise":
        std_map = {1: 0.01, 2: 0.02, 3: 0.03, 4: 0.04, 5: 0.05}
        return AddGaussianNoise(std=std_map.get(severity, 0.03))
    raise ValueError(f"Unsupported corruption: {name}")


def build_eval_corruption_transform(name: Optional[str], severity: int):
    if not name:
        return None
    op = corruption_from_name(name, severity)
    return T.Lambda(op)


SUPPORTED_CORRUPTIONS: Dict[str, str] = {
    "gaussian_blur": "Gaussian low-pass blur",
    "defocus_blur": "Zernike-based defocus blur",
    "gaussian_noise": "Additive white Gaussian noise",
}
