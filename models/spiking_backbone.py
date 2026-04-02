from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
from spikingjelly.activation_based import neuron, surrogate


def _mark_energy_mode(module: nn.Module, mode: str) -> None:
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        module.energy_mode = mode


class SpikingResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.lif1 = neuron.ParametricLIFNode(
            init_tau=2.0,
            surrogate_function=surrogate.ATan(),
            detach_reset=True,
        )
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.lif2 = neuron.ParametricLIFNode(
            init_tau=2.0,
            surrogate_function=surrogate.ATan(),
            detach_reset=True,
        )
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.downsample = nn.Identity()

        _mark_energy_mode(self.conv1, "spike")
        _mark_energy_mode(self.conv2, "spike")
        if isinstance(self.downsample, nn.Sequential):
            _mark_energy_mode(self.downsample[0], "spike")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.lif1(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.dropout(out)
        out = out + residual
        out = self.lif2(out)
        return out


class SpikingResNetBackbone(nn.Module):
    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        stage_channels: Sequence[int] = (64, 128, 256, 512),
        blocks_per_stage: Sequence[int] = (2, 2, 2, 2),
        head_dim: int = 512,
        dropout: float = 0.2,
        use_temporal_attention: bool = True,
    ):
        super().__init__()
        if len(stage_channels) != len(blocks_per_stage):
            raise ValueError("stage_channels and blocks_per_stage must have the same length.")

        self.stem_conv = nn.Conv2d(input_channels, stage_channels[0], kernel_size=3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(stage_channels[0])
        self.stem_lif = neuron.ParametricLIFNode(
            init_tau=2.0,
            surrogate_function=surrogate.ATan(),
            detach_reset=True,
        )
        _mark_energy_mode(self.stem_conv, "dense")

        stages = []
        in_channels = stage_channels[0]
        for stage_idx, (channels, num_blocks) in enumerate(zip(stage_channels, blocks_per_stage)):
            blocks = []
            for block_idx in range(num_blocks):
                stride = 2 if stage_idx > 0 and block_idx == 0 else 1
                blocks.append(
                    SpikingResidualBlock(
                        in_channels=in_channels,
                        out_channels=channels,
                        stride=stride,
                        dropout=dropout if stage_idx >= 2 else 0.0,
                    )
                )
                in_channels = channels
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.ModuleList(stages)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(in_channels, head_dim)
        self.head_lif = neuron.ParametricLIFNode(
            init_tau=2.0,
            surrogate_function=surrogate.ATan(),
            detach_reset=True,
        )
        self.head_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(head_dim, num_classes)
        self.step_score = nn.Linear(head_dim, 1)
        _mark_energy_mode(self.head, "spike")
        _mark_energy_mode(self.classifier, "spike")
        _mark_energy_mode(self.step_score, "spike")

        self.last_attention = None
        self.use_temporal_attention = use_temporal_attention

    def _forward_step(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.stem_conv(x)
        x = self.stem_bn(x)
        x = self.stem_lif(x)

        for stage in self.stages:
            x = stage(x)

        pooled = self.pool(x).flatten(1)
        hidden = self.head(pooled)
        hidden = self.head_lif(hidden)
        hidden = self.head_dropout(hidden)
        logits = self.classifier(hidden)
        score = self.step_score(hidden)
        return logits, score

    def forward(self, x_seq: torch.Tensor, return_aux: bool = False):
        step_logits = []
        step_scores = []

        for t in range(x_seq.shape[0]):
            logits_t, score_t = self._forward_step(x_seq[t])
            step_logits.append(logits_t)
            step_scores.append(score_t)

        stacked_logits = torch.stack(step_logits, dim=0)
        stacked_scores = torch.stack(step_scores, dim=0)
        if self.use_temporal_attention:
            attention = torch.softmax(stacked_scores, dim=0)
        else:
            attention = torch.full_like(stacked_scores, 1.0 / stacked_scores.shape[0])
        self.last_attention = attention.detach()
        logits = (stacked_logits * attention).sum(dim=0)

        if not return_aux:
            return logits

        aux: Dict[str, torch.Tensor] = {
            "step_logits": stacked_logits,
            "step_attention": attention.squeeze(-1),
        }
        return logits, aux
