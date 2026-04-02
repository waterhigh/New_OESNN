from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn
from spikingjelly.activation_based import functional


ENERGY_PER_MAC_PJ = 4.6
ENERGY_PER_AC_PJ = 0.9


@dataclass
class LayerEnergyStat:
    name: str
    kind: str
    ops: float
    density: float
    estimated_energy_pj: float


class EnergyProfiler:
    def __init__(self, model: nn.Module):
        self.model = model
        self.handles: List[torch.utils.hooks.RemovableHandle] = []
        self.layer_stats: List[LayerEnergyStat] = []
        self.total_mac_ops = 0.0
        self.total_ac_ops = 0.0

    def _count_conv_ops(self, module: nn.Conv2d, x: torch.Tensor, y: torch.Tensor) -> float:
        batch = x.shape[0]
        out_h, out_w = y.shape[-2:]
        kernel_ops = module.kernel_size[0] * module.kernel_size[1] * (module.in_channels / module.groups)
        return float(batch * module.out_channels * out_h * out_w * kernel_ops)

    def _count_linear_ops(self, module: nn.Linear, x: torch.Tensor) -> float:
        batch = x.shape[0]
        return float(batch * module.in_features * module.out_features)

    def _hook(self, name: str, module: nn.Module, inputs, output) -> None:
        x = inputs[0].detach()

        if isinstance(module, nn.Conv2d):
            ops = self._count_conv_ops(module, x, output.detach())
        elif isinstance(module, nn.Linear):
            ops = self._count_linear_ops(module, x)
        else:
            return

        energy_mode = getattr(module, "energy_mode", "dense")
        if energy_mode == "spike":
            density = float(x.ne(0).float().mean().item())
            self.total_ac_ops += ops * density
            energy = ops * density * ENERGY_PER_AC_PJ
            kind = "AC"
        else:
            density = 1.0
            self.total_mac_ops += ops
            energy = ops * ENERGY_PER_MAC_PJ
            kind = "MAC"

        self.layer_stats.append(
            LayerEnergyStat(
                name=name,
                kind=kind,
                ops=ops,
                density=density,
                estimated_energy_pj=energy,
            )
        )

    def attach(self) -> None:
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                self.handles.append(module.register_forward_hook(lambda m, i, o, n=name: self._hook(n, m, i, o)))

    def clear(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def profile(self, batch: torch.Tensor) -> Dict[str, float]:
        self.layer_stats.clear()
        self.total_mac_ops = 0.0
        self.total_ac_ops = 0.0
        self.attach()

        self.model.eval()
        with torch.no_grad():
            functional.reset_net(self.model)
            _ = self.model(batch)
            functional.reset_net(self.model)

        self.clear()
        total_energy = self.total_mac_ops * ENERGY_PER_MAC_PJ + self.total_ac_ops * ENERGY_PER_AC_PJ
        return {
            "mac_ops": self.total_mac_ops,
            "ac_ops": self.total_ac_ops,
            "total_energy_pj": total_energy,
            "notes": "Optical FFT/IFFT simulation cost is not counted; this estimate assumes passive optical front-end hardware.",
        }
