from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def _replace_first_conv(module: nn.Module, in_channels: int) -> None:
    for name, layer in module.named_modules():
        if isinstance(layer, nn.Conv2d):
            if layer.in_channels == in_channels:
                return
            old_weight = layer.weight.data
            new_conv = nn.Conv2d(
                in_channels,
                layer.out_channels,
                kernel_size=layer.kernel_size,
                stride=layer.stride,
                padding=layer.padding,
                bias=layer.bias is not None,
            )
            with torch.no_grad():
                if old_weight.shape[1] == 3:
                    if in_channels == 1:
                        new_conv.weight[:, 0:1, :, :] = old_weight.mean(dim=1, keepdim=True)
                    elif in_channels == 4:
                        new_conv.weight[:, 0:3, :, :] = old_weight
                        new_conv.weight[:, 3:4, :, :] = old_weight.mean(dim=1, keepdim=True)
                    else:
                        for i in range(in_channels):
                            new_conv.weight[:, i:i+1, :, :] = old_weight[:, i % 3:i % 3 + 1, :, :]
            if layer.bias is not None:
                new_conv.bias.data = layer.bias.data.clone()
            parent = module
            if name:
                parts = name.split(".")
                for p in parts[:-1]:
                    parent = getattr(parent, p)
                setattr(parent, parts[-1], new_conv)
            else:
                raise ValueError("Unable to replace first conv")
            return


def _build_backbone(arch: str, in_channels: int, pretrained: bool) -> Tuple[nn.Module, int, nn.Module]:
    weights = None
    if pretrained:
        if arch == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT
        elif arch == "resnet34":
            weights = models.ResNet34_Weights.DEFAULT
        elif arch == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT
        elif arch == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT
        elif arch == "densenet121":
            weights = models.DenseNet121_Weights.DEFAULT
        elif arch == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT

    if arch == "resnet50":
        model = models.resnet50(weights=weights)
        feature_dim = model.fc.in_features
        features = nn.Sequential(*list(model.children())[:-2])
        target_layer = model.layer4[-1]
    elif arch == "resnet34":
        model = models.resnet34(weights=weights)
        feature_dim = model.fc.in_features
        features = nn.Sequential(*list(model.children())[:-2])
        target_layer = model.layer4[-1]
    elif arch == "resnet18":
        model = models.resnet18(weights=weights)
        feature_dim = model.fc.in_features
        features = nn.Sequential(*list(model.children())[:-2])
        target_layer = model.layer4[-1]
    elif arch == "convnext_tiny":
        model = models.convnext_tiny(weights=weights)
        feature_dim = model.classifier[2].in_features
        features = model.features
        target_layer = model.features[-1]
    elif arch == "densenet121":
        model = models.densenet121(weights=weights)
        feature_dim = model.classifier.in_features
        features = model.features
        target_layer = model.features[-1]
    elif arch == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights)
        feature_dim = model.classifier[1].in_features
        features = model.features
        target_layer = model.features[-1]
    else:
        raise ValueError(f"Unsupported backbone: {arch}")

    if in_channels != 3:
        _replace_first_conv(model, in_channels=in_channels)
        _replace_first_conv(features, in_channels=in_channels)

    return features, feature_dim, target_layer


class TwoStreamModel(nn.Module):
    def __init__(
        self,
        ct_arch: str = "resnet50",
        ppc_arch: str = "resnet50",
        ct_in_channels: int = 1,
        ppc_in_channels: int = 1,
        pretrained: bool = True,
        dropout: float = 0.2,
        fusion: str = "concat",
        fusion_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.ct_backbone, self.ct_dim, self.ct_target_layer = _build_backbone(ct_arch, ct_in_channels, pretrained)
        self.ppc_backbone, self.ppc_dim, _ = _build_backbone(ppc_arch, ppc_in_channels, pretrained)
        self.dropout = nn.Dropout(dropout)
        self.fusion = fusion
        self.fusion_dim = fusion_dim

        self.ct_proj = None
        self.ppc_proj = None
        self.ct_gate = None
        self.ppc_gate = None

        if self.fusion in {"sum", "gated_sum"}:
            dim = self.fusion_dim or min(self.ct_dim, self.ppc_dim)
            self.ct_proj = nn.Linear(self.ct_dim, dim)
            self.ppc_proj = nn.Linear(self.ppc_dim, dim)
            if self.fusion == "gated_sum":
                self.ct_gate = nn.Linear(dim, dim)
                self.ppc_gate = nn.Linear(dim, dim)
            head_in = dim
        else:
            if self.fusion == "gated_concat":
                self.ct_gate = nn.Linear(self.ct_dim, self.ct_dim)
                self.ppc_gate = nn.Linear(self.ppc_dim, self.ppc_dim)
            head_in = self.ct_dim + self.ppc_dim

        self.head = nn.Linear(head_in, 1)

    def forward(self, ct: torch.Tensor, ppc: torch.Tensor) -> torch.Tensor:
        ct_feat = self.ct_backbone(ct)
        ppc_feat = self.ppc_backbone(ppc)
        ct_vec = F.adaptive_avg_pool2d(ct_feat, 1).view(ct_feat.size(0), -1)
        ppc_vec = F.adaptive_avg_pool2d(ppc_feat, 1).view(ppc_feat.size(0), -1)
        if self.fusion == "sum":
            ct_vec = self.ct_proj(ct_vec) if self.ct_proj is not None else ct_vec
            ppc_vec = self.ppc_proj(ppc_vec) if self.ppc_proj is not None else ppc_vec
            feats = ct_vec + ppc_vec
        elif self.fusion == "gated_sum":
            ct_vec = self.ct_proj(ct_vec) if self.ct_proj is not None else ct_vec
            ppc_vec = self.ppc_proj(ppc_vec) if self.ppc_proj is not None else ppc_vec
            ct_gate = torch.sigmoid(self.ct_gate(ct_vec)) if self.ct_gate is not None else 1.0
            ppc_gate = torch.sigmoid(self.ppc_gate(ppc_vec)) if self.ppc_gate is not None else 1.0
            feats = (ct_vec * ct_gate) + (ppc_vec * ppc_gate)
        else:
            if self.fusion == "gated_concat":
                ct_gate = torch.sigmoid(self.ct_gate(ct_vec)) if self.ct_gate is not None else 1.0
                ppc_gate = torch.sigmoid(self.ppc_gate(ppc_vec)) if self.ppc_gate is not None else 1.0
                ct_vec = ct_vec * ct_gate
                ppc_vec = ppc_vec * ppc_gate
            feats = torch.cat([ct_vec, ppc_vec], dim=1)
        feats = self.dropout(feats)
        return self.head(feats)
