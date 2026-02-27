from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from torchvision import models


def _replace_first_conv(module: nn.Module, in_channels: int, pretrained: bool) -> None:
    """
    Replace first conv layer to support different number of input channels.

    For multi-channel input (e.g., CT + bleeding mask):
    - If in_channels=2: [CT, Bleeding] - initialize both from RGB average
    - If in_channels=4: [CT_prev, CT_center, CT_next, Bleeding] - use RGB for CT, average for bleeding
    - If in_channels=1: [Grayscale CT] - average RGB weights
    """
    # Find first Conv2d in module
    for name, layer in module.named_modules():
        if isinstance(layer, nn.Conv2d):
            if layer.in_channels == in_channels:
                return

            old_weight = layer.weight.data  # [out_channels, 3, H, W]

            new_conv = nn.Conv2d(
                in_channels,
                layer.out_channels,
                kernel_size=layer.kernel_size,
                stride=layer.stride,
                padding=layer.padding,
                bias=layer.bias is not None,
            )

            # Initialize weights intelligently
            if pretrained and layer.weight.shape[1] == 3:
                with torch.no_grad():
                    if in_channels == 1:
                        # Single channel: average RGB
                        new_conv.weight[:, 0:1, :, :] = old_weight.mean(dim=1, keepdim=True)

                    elif in_channels == 2:
                        # 2 channels: [CT, Bleeding]
                        # Both channels initialized from RGB average
                        rgb_avg = old_weight.mean(dim=1, keepdim=True)
                        new_conv.weight[:, 0:1, :, :] = rgb_avg
                        new_conv.weight[:, 1:2, :, :] = rgb_avg * 0.5  # Scale down bleeding channel

                    elif in_channels == 4:
                        # 4 channels: [CT_prev, CT_center, CT_next, Bleeding]
                        # First 3 channels: copy RGB weights directly
                        new_conv.weight[:, 0:3, :, :] = old_weight
                        # 4th channel (bleeding): initialize with RGB average
                        new_conv.weight[:, 3:4, :, :] = old_weight.mean(dim=1, keepdim=True) * 0.5

                    else:
                        # Other cases: replicate or average as needed
                        if in_channels < 3:
                            new_conv.weight[:, :in_channels, :, :] = old_weight[:, :in_channels, :, :]
                        else:
                            # Replicate RGB weights
                            for i in range(in_channels):
                                new_conv.weight[:, i:i+1, :, :] = old_weight[:, i % 3:i % 3 + 1, :, :]

            # Copy bias if exists
            if layer.bias is not None:
                new_conv.bias.data = layer.bias.data.clone()

            # Assign back into parent
            parent = module
            if name:
                parts = name.split(".")
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], new_conv)
            else:
                raise ValueError("Unable to replace first conv")
            return


def build_torchvision_model(
    arch: Literal[
        "resnet18",
        "resnet34",
        "resnet50",
        "vgg16",
        "densenet121",
        "efficientnet_b0",
        "convnext_tiny",
        "swin_t",
        "vit_b_16",
    ],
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
        elif arch == "vgg16":
            weights = models.VGG16_Weights.DEFAULT
        elif arch == "densenet121":
            weights = models.DenseNet121_Weights.DEFAULT
        elif arch == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT
        elif arch == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT
        elif arch == "swin_t":
            weights = models.Swin_T_Weights.DEFAULT
        elif arch == "vit_b_16":
            weights = models.ViT_B_16_Weights.DEFAULT

    if arch == "resnet18":
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif arch == "resnet34":
        model = models.resnet34(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif arch == "resnet50":
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif arch == "vgg16":
        model = models.vgg16(weights=weights)
        model.classifier[6] = nn.Linear(model.classifier[6].in_features, 1)
    elif arch == "densenet121":
        model = models.densenet121(weights=weights)
        model.classifier = nn.Linear(model.classifier.in_features, 1)
    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    elif arch == "convnext_tiny":
        model = models.convnext_tiny(weights=weights)
        model.classifier[2] = nn.Linear(model.classifier[2].in_features, 1)
    elif arch == "swin_t":
        model = models.swin_t(weights=weights)
        model.head = nn.Linear(model.head.in_features, 1)
    elif arch == "vit_b_16":
        model = models.vit_b_16(weights=weights)
        model.heads.head = nn.Linear(model.heads.head.in_features, 1)
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    if in_channels != 3:
        _replace_first_conv(model, in_channels=in_channels, pretrained=pretrained)

    return model
