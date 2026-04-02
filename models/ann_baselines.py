from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class ResNetBaseline(nn.Module):
    def __init__(self, model_name: str, num_classes: int, in_channels: int = 3):
        super().__init__()
        if model_name == "resnet18":
            backbone = models.resnet18(weights=None)
        elif model_name == "resnet50":
            backbone = models.resnet50(weights=None)
        else:
            raise ValueError(f"Unsupported baseline: {model_name}")

        backbone.conv1 = nn.Conv2d(
            in_channels,
            backbone.conv1.out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        backbone.maxpool = nn.Identity()

        backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
        self.model = backbone

        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                module.energy_mode = "dense"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def build_ann_baseline(model_name: str, num_classes: int, in_channels: int) -> nn.Module:
    return ResNetBaseline(model_name=model_name, num_classes=num_classes, in_channels=in_channels)
