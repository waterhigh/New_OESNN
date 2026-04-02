from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


OPTICAL_VARIANTS = ("full", "phase_only", "amplitude_only")
ROUTING_STRATEGIES = ("learned", "fixed", "uniform")
MODE_PRESETS = ("full", "minimal", "edge_only", "texture_only", "symmetric")


@dataclass(frozen=True)
class OpticalMode:
    l: int
    p: int
    name: str


def default_optical_modes() -> List[OpticalMode]:
    return [
        OpticalMode(l=0, p=0, name="lowpass"),
        OpticalMode(l=1, p=0, name="edge_cw"),
        OpticalMode(l=-1, p=0, name="edge_ccw"),
        OpticalMode(l=2, p=0, name="fine_edge"),
        OpticalMode(l=0, p=1, name="ring_texture"),
        OpticalMode(l=1, p=1, name="corner_texture"),
    ]


def get_optical_modes(mode_preset: str = "full") -> List[OpticalMode]:
    mode_preset = mode_preset.lower()
    modes = default_optical_modes()

    if mode_preset == "full":
        return modes
    if mode_preset == "minimal":
        return [modes[0], modes[1], modes[4]]
    if mode_preset == "edge_only":
        return [modes[1], modes[2], modes[3]]
    if mode_preset == "texture_only":
        return [modes[0], modes[4], modes[5]]
    if mode_preset == "symmetric":
        return [modes[0], modes[1], modes[2], modes[4]]
    raise ValueError(f"Unsupported mode preset: {mode_preset}")


class LaguerreGaussianBank(nn.Module):
    def __init__(
        self,
        system_size: int = 32,
        modes: Sequence[OpticalMode] | None = None,
        initial_w0: float = 0.18,
        min_w0: float = 0.05,
        optical_variant: str = "full",
        learnable_w0: bool = True,
        learnable_gain: bool = True,
    ):
        super().__init__()
        if optical_variant not in OPTICAL_VARIANTS:
            raise ValueError(f"Unsupported optical_variant: {optical_variant}")

        self.system_size = system_size
        self.modes = list(modes or default_optical_modes())
        self.min_w0 = min_w0
        self.optical_variant = optical_variant

        fx = torch.fft.fftfreq(system_size, d=1.0)
        fy = torch.fft.fftfreq(system_size, d=1.0)
        uu, vv = torch.meshgrid(fx, fy, indexing="ij")
        rho = torch.sqrt(uu**2 + vv**2)
        phi = torch.atan2(vv, uu)

        self.register_buffer("rho", rho)
        self.register_buffer("phi", phi)

        softplus_arg = math.log(math.exp(initial_w0 - min_w0) - 1.0)
        self.log_w0 = nn.Parameter(torch.full((len(self.modes),), softplus_arg), requires_grad=learnable_w0)
        self.mode_gain = nn.Parameter(torch.zeros(len(self.modes)), requires_grad=learnable_gain)

    def positive_w0(self) -> torch.Tensor:
        return F.softplus(self.log_w0) + self.min_w0

    def _associated_laguerre(self, p: int, alpha: int, x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        for m in range(p + 1):
            coeff = ((-1) ** m) * math.comb(p + alpha, p - m) / math.factorial(m)
            out = out + coeff * (x**m)
        return out

    def build_transfer_functions(self) -> torch.Tensor:
        filters = []
        w0_values = self.positive_w0()

        for idx, mode in enumerate(self.modes):
            w0 = w0_values[idx]
            x = 2.0 * (self.rho**2) / (w0**2 + 1e-8)
            laguerre = self._associated_laguerre(mode.p, abs(mode.l), x)
            amplitude = ((math.sqrt(2.0) * self.rho) / (w0 + 1e-8)) ** abs(mode.l)
            amplitude = amplitude * laguerre * torch.exp(-(self.rho**2) / (w0**2 + 1e-8))
            phase = torch.exp(1j * mode.l * self.phi)

            if self.optical_variant == "full":
                transfer = amplitude * phase
            elif self.optical_variant == "phase_only":
                transfer = phase
            elif self.optical_variant == "amplitude_only":
                transfer = amplitude.to(torch.complex64)
            else:
                raise ValueError(f"Unsupported optical_variant: {self.optical_variant}")

            transfer = transfer / (transfer.abs().amax() + 1e-8)
            transfer = transfer * self.mode_gain[idx].exp()
            filters.append(transfer)
        return torch.stack(filters, dim=0)

    def _to_luminance(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:
            return x
        weights = x.new_tensor([0.2989, 0.5870, 0.1140]).view(1, 3, 1, 1)
        return (x[:, :3] * weights).sum(dim=1, keepdim=True)

    def forward(self, x: torch.Tensor) -> dict:
        if x.shape[-1] != self.system_size or x.shape[-2] != self.system_size:
            x = F.interpolate(x, size=(self.system_size, self.system_size), mode="bilinear", align_corners=False)

        luminance = self._to_luminance(x)
        field = torch.fft.fftshift(torch.fft.fft2(luminance.squeeze(1)))
        filters = self.build_transfer_functions().to(field.dtype)

        responses = []
        for idx in range(filters.shape[0]):
            filtered = torch.fft.ifft2(torch.fft.ifftshift(field * filters[idx].unsqueeze(0)))
            intensity = torch.abs(filtered) ** 2
            responses.append(intensity.unsqueeze(1))

        mode_maps = torch.cat(responses, dim=1)
        flat = mode_maps.flatten(2)
        mean = flat.mean(dim=-1, keepdim=True).unsqueeze(-1)
        std = flat.std(dim=-1, keepdim=True).unsqueeze(-1)
        mode_maps = (mode_maps - mean) / (std + 1e-6)

        return {
            "resized_input": x,
            "luminance": luminance,
            "mode_maps": mode_maps,
            "filters": filters,
            "w0": self.positive_w0(),
            "optical_variant": self.optical_variant,
        }


class StepwiseModeRouter(nn.Module):
    def __init__(self, num_modes: int, time_steps: int, routing_strategy: str = "learned"):
        super().__init__()
        if routing_strategy not in ROUTING_STRATEGIES:
            raise ValueError(f"Unsupported routing_strategy: {routing_strategy}")

        self.num_modes = num_modes
        self.time_steps = time_steps
        self.routing_strategy = routing_strategy
        self.base_logits = nn.Parameter(self._build_schedule(num_modes, time_steps))
        self.context_net = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(16, time_steps * num_modes),
        )

        if routing_strategy != "learned":
            for param in self.context_net.parameters():
                param.requires_grad = False

    def _build_schedule(self, num_modes: int, time_steps: int) -> torch.Tensor:
        logits = torch.full((time_steps, num_modes), -1.25)
        templates = [
            [1.75, 0.40, 0.40, -0.2, 0.65, -0.1],
            [0.20, 1.70, 1.70, 0.30, -0.2, 0.40],
            [-0.1, 0.40, 0.40, 1.70, 0.25, 1.10],
            [0.55, -0.1, -0.1, 0.45, 1.50, 1.25],
            [0.25, 1.10, 0.75, 1.20, 0.45, 0.60],
            [1.05, 0.55, 0.55, 0.45, 0.95, 0.75],
        ]
        for t in range(time_steps):
            template = templates[t % len(templates)]
            logits[t, : min(num_modes, len(template))] = torch.tensor(template[:num_modes], dtype=logits.dtype)
        return logits

    def forward(self, luminance: torch.Tensor) -> torch.Tensor:
        batch = luminance.shape[0]

        if self.routing_strategy == "uniform":
            return torch.ones(
                batch,
                self.time_steps,
                self.num_modes,
                device=luminance.device,
                dtype=luminance.dtype,
            )

        if self.routing_strategy == "fixed":
            return torch.sigmoid(self.base_logits).unsqueeze(0).expand(batch, -1, -1)

        delta = self.context_net(luminance).view(batch, self.time_steps, self.num_modes)
        gates = torch.sigmoid(self.base_logits.unsqueeze(0) + 0.35 * torch.tanh(delta))
        return gates
