from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from torchvision import models


def _make_resnet(arch: str, weights):
    if arch == "resnet18":
        return models.resnet18(weights=weights)
    if arch == "resnet34":
        return models.resnet34(weights=weights)
    if arch == "resnet50":
        return models.resnet50(weights=weights)
    raise ValueError(f"Unsupported resnet arch: {arch}")


def build_resnet(
    arch: Literal["resnet18", "resnet34", "resnet50"] = "resnet18",
    in_channels: int = 1,
    pretrained: bool = False,
) -> nn.Module:
    weights = None
    if pretrained:
        if arch == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT
        elif arch == "resnet34":
            weights = models.ResNet34_Weights.DEFAULT
        elif arch == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT
    model = _make_resnet(arch, weights)

    if in_channels != 3:
        orig_conv = model.conv1
        new_conv = nn.Conv2d(
            in_channels,
            orig_conv.out_channels,
            kernel_size=orig_conv.kernel_size,
            stride=orig_conv.stride,
            padding=orig_conv.padding,
            bias=orig_conv.bias is not None,
        )
        if pretrained and orig_conv.weight.shape[1] == 3:
            with torch.no_grad():
                new_conv.weight[:] = orig_conv.weight.mean(dim=1, keepdim=True)
        model.conv1 = new_conv

    model.fc = nn.Linear(model.fc.in_features, 1)
    return model
