from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _default_target_layer(model: torch.nn.Module):
    if hasattr(model, "layer4"):
        return model.layer4[-1]
    if hasattr(model, "features"):
        return model.features[-1]
    raise ValueError("Unable to infer target layer for Grad-CAM")


def resolve_target_layer(model: torch.nn.Module, name: Optional[str] = None):
    if name is None:
        return _default_target_layer(model)
    if "." in name:
        module: torch.nn.Module = model
        for part in name.split("."):
            if (part.isdigit() or (part.startswith("-") and part[1:].isdigit())) and isinstance(module, (nn.Sequential, nn.ModuleList)):
                module = module[int(part)]
            else:
                if not hasattr(module, part):
                    raise ValueError(f"Model has no layer named {name}")
                module = getattr(module, part)
        return module
    if hasattr(model, name):
        layer = getattr(model, name)
        if isinstance(layer, torch.nn.Sequential):
            return layer[-1]
        return layer
    raise ValueError(f"Model has no layer named {name}")


_DEFAULT_GRADCAM_LAYER_BY_ARCH = {
    "resnet18": "layer4",
    "resnet34": "layer4",
    "resnet50": "layer4",
    "vgg16": "features",
    "densenet121": "features",
    "efficientnet_b0": "features",
    "convnext_tiny": "features",
    "swin_t": "features",
    "vit_b_16": "conv_proj",
    "simple_cnn": "features",
}


def get_gradcam_target_layer(
    model: torch.nn.Module,
    arch: Optional[str] = None,
    target_name: Optional[str] = None,
) -> torch.nn.Module:
    attempted = []
    if target_name:
        attempted.append(target_name)
        try:
            return resolve_target_layer(model, target_name)
        except ValueError:
            pass

    if arch:
        fallback = _DEFAULT_GRADCAM_LAYER_BY_ARCH.get(arch)
        if fallback:
            attempted.append(fallback)
            try:
                return resolve_target_layer(model, fallback)
            except ValueError:
                pass

    try:
        return _default_target_layer(model)
    except ValueError as exc:
        tried = ", ".join(attempted) if attempted else "none"
        raise ValueError(
            f"Could not resolve Grad-CAM target layer. Tried: {tried}. "
            "Set gradcam.target_layer in config to a valid module name."
        ) from exc


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: Optional[torch.nn.Module] = None) -> None:
        self.model = model
        self.target_layer = target_layer or _default_target_layer(model)
        self.activations = None
        self.gradients = None
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(_, __, output):
            self.activations = output.detach()

        def backward_hook(_, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    @torch.no_grad()
    def _normalize_cam(self, cam: torch.Tensor) -> torch.Tensor:
        cam = cam - cam.min()
        denom = cam.max() + 1e-8
        if denom > 0:
            cam = cam / denom
        return cam

    def generate(self, input_tensor: torch.Tensor, target_index: Optional[int] = None) -> torch.Tensor:
        self.model.zero_grad(set_to_none=True)
        output = self.model(input_tensor)
        if output.ndim == 2 and output.shape[1] == 1:
            target = output[:, 0]
        elif output.ndim == 1:
            target = output
        else:
            if target_index is None:
                target_index = int(torch.argmax(output, dim=1).item())
            target = output[:, target_index]
        target.backward(torch.ones_like(target))
        if self.gradients is None or self.activations is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")
        activations = self.activations
        gradients = self.gradients
        # Handle channel-last activations (e.g., torchvision Swin-T features output: [B, H, W, C])
        if activations.ndim == 4:
            in_feat = None
            if hasattr(self.model, "head") and hasattr(self.model.head, "in_features"):
                in_feat = self.model.head.in_features
            if in_feat is not None and activations.shape[-1] == in_feat and activations.shape[1] != in_feat:
                activations = activations.permute(0, 3, 1, 2)
                gradients = gradients.permute(0, 3, 1, 2)
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze(0).squeeze(0)
        cam = self._normalize_cam(cam)
        return cam
