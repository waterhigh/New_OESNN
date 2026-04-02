from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from .optical_frontend import (
    MODE_PRESETS,
    OPTICAL_VARIANTS,
    ROUTING_STRATEGIES,
    LaguerreGaussianBank,
    StepwiseModeRouter,
    get_optical_modes,
)
from .spiking_backbone import SpikingResNetBackbone


class OpticalSpikingResNet(nn.Module):
    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        time_steps: int = 4,
        optical_size: int = 32,
        stage_channels: Sequence[int] = (64, 128, 256, 512),
        blocks_per_stage: Sequence[int] = (2, 2, 2, 2),
        head_dim: int = 512,
        dropout: float = 0.2,
        enable_optical: bool = True,
        use_raw_input: bool = True,
        optical_variant: str = "full",
        mode_preset: str = "full",
        routing_strategy: str = "learned",
        learnable_w0: bool = True,
        learnable_gain: bool = True,
        use_temporal_attention: bool = True,
    ):
        super().__init__()
        if optical_variant not in OPTICAL_VARIANTS:
            raise ValueError(f"Unsupported optical_variant: {optical_variant}")
        if mode_preset not in MODE_PRESETS:
            raise ValueError(f"Unsupported mode_preset: {mode_preset}")
        if routing_strategy not in ROUTING_STRATEGIES:
            raise ValueError(f"Unsupported routing_strategy: {routing_strategy}")
        if not enable_optical and not use_raw_input:
            raise ValueError("At least one of enable_optical or use_raw_input must be True.")

        self.input_channels = input_channels
        self.time_steps = time_steps
        self.optical_size = optical_size
        self.enable_optical = enable_optical
        self.use_raw_input = use_raw_input
        self.optical_variant = optical_variant
        self.mode_preset = mode_preset
        self.routing_strategy = routing_strategy
        self.learnable_w0 = learnable_w0
        self.learnable_gain = learnable_gain
        self.use_temporal_attention = use_temporal_attention

        self.optical_bank = None
        self.router = None
        num_optical_channels = 0

        if enable_optical:
            modes = get_optical_modes(mode_preset)
            self.optical_bank = LaguerreGaussianBank(
                system_size=optical_size,
                modes=modes,
                optical_variant=optical_variant,
                learnable_w0=learnable_w0,
                learnable_gain=learnable_gain,
            )
            self.router = StepwiseModeRouter(
                num_modes=len(modes),
                time_steps=time_steps,
                routing_strategy=routing_strategy,
            )
            num_optical_channels = len(modes)

        backbone_input_channels = (input_channels if use_raw_input else 0) + num_optical_channels
        self.backbone = SpikingResNetBackbone(
            input_channels=backbone_input_channels,
            num_classes=num_classes,
            stage_channels=stage_channels,
            blocks_per_stage=blocks_per_stage,
            head_dim=head_dim,
            dropout=dropout,
            use_temporal_attention=use_temporal_attention,
        )

    def no_weight_decay_param_names(self):
        names = set()
        if self.optical_bank is not None:
            if self.optical_bank.log_w0.requires_grad:
                names.add("optical_bank.log_w0")
            if self.optical_bank.mode_gain.requires_grad:
                names.add("optical_bank.mode_gain")
        return names

    def config_dict(self):
        return {
            "time_steps": self.time_steps,
            "optical_size": self.optical_size,
            "enable_optical": self.enable_optical,
            "use_raw_input": self.use_raw_input,
            "optical_variant": self.optical_variant,
            "mode_preset": self.mode_preset,
            "routing_strategy": self.routing_strategy,
            "learnable_w0": self.learnable_w0,
            "learnable_gain": self.learnable_gain,
            "use_temporal_attention": self.use_temporal_attention,
        }

    def _build_sequence_without_optics(self, x: torch.Tensor):
        sequence = [x for _ in range(self.time_steps)]
        x_seq = torch.stack(sequence, dim=0)
        aux = {
            "mode_gates": None,
            "w0": None,
            "mode_names": [],
        }
        return x_seq, aux

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        if not self.enable_optical:
            x_seq, optical_aux = self._build_sequence_without_optics(x)
            if not return_aux:
                return self.backbone(x_seq, return_aux=False)

            logits, aux = self.backbone(x_seq, return_aux=True)
            aux.update(optical_aux)
            return logits, aux

        optical = self.optical_bank(x)
        resized = optical["resized_input"]
        mode_maps = optical["mode_maps"]
        gates = self.router(optical["luminance"])

        sequence = []
        for t in range(self.time_steps):
            step_parts = []
            if self.use_raw_input:
                step_parts.append(resized)

            gated_modes = mode_maps * gates[:, t].unsqueeze(-1).unsqueeze(-1)
            step_parts.append(gated_modes)
            step_input = torch.cat(step_parts, dim=1)
            sequence.append(step_input)

        x_seq = torch.stack(sequence, dim=0)

        if not return_aux:
            return self.backbone(x_seq, return_aux=False)

        logits, aux = self.backbone(x_seq, return_aux=True)
        aux.update(
            {
                "mode_gates": gates,
                "w0": optical["w0"],
                "mode_names": [mode.name for mode in self.optical_bank.modes],
                "optical_variant": optical["optical_variant"],
            }
        )
        return logits, aux
