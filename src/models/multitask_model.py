"""
Multi-Task Model for Fracture Classification with Auxiliary Tasks

Architecture:
- Shared backbone (ResNet, EfficientNet, etc.)
- Multiple task-specific heads:
  1. Classification head: Fracture (binary)
  2. Segmentation head: Bleeding mask
  3. Segmentation head: Parenchymal mask
  4. Classification head: Hemorrhage type (multi-class)

The auxiliary tasks help the model learn better anatomical features.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
import torchvision.models as models


class MultiTaskHead(nn.Module):
    """Task-specific head for multi-task learning"""

    def __init__(self, in_features: int, out_features: int, task_type: str = 'classification'):
        super().__init__()
        self.task_type = task_type

        if task_type == 'classification':
            # Simple classifier head
            self.head = nn.Sequential(
                nn.Linear(in_features, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(512, out_features),
            )
        elif task_type == 'segmentation':
            # Segmentation head with upsampling
            self.head = nn.Sequential(
                nn.Conv2d(in_features, 256, 3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, out_features, 1),
            )

    def forward(self, x):
        return self.head(x)


class TransformerBackbone(nn.Module):
    """Wrapper for transformer backbones to return pooled features."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self.model, "forward_features"):
            return self.model.forward_features(x)
        return self.model(x)


class MultiTaskCTModel(nn.Module):
    """
    Multi-task model for CT fracture classification

    Tasks:
    - Main: Fracture classification (binary)
    - Auxiliary: Bleeding segmentation
    - Auxiliary: Parenchymal segmentation
    - Auxiliary: Hemorrhage type classification
    """

    def __init__(
        self,
        backbone: str = 'resnet50',
        pretrained: bool = False,
        in_channels: int = 1,
        num_hemorrhage_types: int = 6,
        use_bleeding_task: bool = True,
        use_parenchymal_task: bool = True,
        use_hemorrhage_type_task: bool = True,
    ):
        super().__init__()

        self.use_bleeding = use_bleeding_task
        self.use_parenchymal = use_parenchymal_task
        self.use_hemorrhage_type = use_hemorrhage_type_task

        # Build backbone
        self.backbone, self.feature_dim = self._build_backbone(
            backbone, pretrained, in_channels
        )

        # Main task: Fracture classification
        self.fracture_head = MultiTaskHead(
            in_features=self.feature_dim,
            out_features=1,
            task_type='classification'
        )

        # Auxiliary task 1: Bleeding segmentation
        if use_bleeding_task:
            self.bleeding_head = MultiTaskHead(
                in_features=self.feature_dim,
                out_features=1,
                task_type='segmentation'
            )

        # Auxiliary task 2: Parenchymal segmentation
        if use_parenchymal_task:
            self.parenchymal_head = MultiTaskHead(
                in_features=self.feature_dim,
                out_features=1,
                task_type='segmentation'
            )

        # Auxiliary task 3: Hemorrhage type classification
        if use_hemorrhage_type_task:
            self.hemorrhage_type_head = MultiTaskHead(
                in_features=self.feature_dim,
                out_features=num_hemorrhage_types,
                task_type='classification'
            )

    def _build_backbone(self, backbone: str, pretrained: bool, in_channels: int):
        """Build feature extractor backbone"""

        if backbone == 'resnet18':
            model = models.resnet18(pretrained=pretrained)
            feature_dim = 512
        elif backbone == 'resnet34':
            model = models.resnet34(pretrained=pretrained)
            feature_dim = 512
        elif backbone == 'resnet50':
            model = models.resnet50(pretrained=pretrained)
            feature_dim = 2048
        elif backbone == 'efficientnet_b0':
            model = models.efficientnet_b0(pretrained=pretrained)
            feature_dim = 1280
        elif backbone == 'densenet121':
            model = models.densenet121(pretrained=pretrained)
            feature_dim = 1024
        elif backbone == 'convnext_tiny':
            model = models.convnext_tiny(pretrained=pretrained)
            feature_dim = 768
        elif backbone == 'swin_t':
            model = models.swin_t(pretrained=pretrained)
            feature_dim = model.head.in_features
            return TransformerBackbone(model), feature_dim
        elif backbone == 'vit_b_16':
            model = models.vit_b_16(pretrained=pretrained)
            feature_dim = model.heads.head.in_features
            return TransformerBackbone(model), feature_dim
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        # Modify first conv for 1-channel input
        if in_channels == 1:
            if 'resnet' in backbone:
                model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            elif 'efficientnet' in backbone:
                model.features[0][0] = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False)
            elif 'densenet' in backbone:
                model.features.conv0 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            elif 'convnext' in backbone:
                model.features[0][0] = nn.Conv2d(1, 96, kernel_size=4, stride=4, padding=0, bias=False)

        # Remove final classifier
        if 'resnet' in backbone:
            modules = list(model.children())[:-2]  # Remove avgpool and fc
        elif 'efficientnet' in backbone:
            modules = list(model.children())[:-1]  # Remove classifier
        elif 'densenet' in backbone:
            modules = [model.features]
        elif 'convnext' in backbone:
            modules = [model.features]

        backbone_model = nn.Sequential(*modules)

        return backbone_model, feature_dim

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass

        Args:
            x: Input images [B, 1, H, W]

        Returns:
            Dictionary with task outputs:
            - fracture: [B, 1] - Fracture logits
            - bleeding_mask: [B, 1, H, W] - Bleeding segmentation (if enabled)
            - parenchymal_mask: [B, 1, H, W] - Parenchymal segmentation (if enabled)
            - hemorrhage_type: [B, num_types] - Hemorrhage type logits (if enabled)
        """
        batch_size = x.size(0)

        # Extract features
        if isinstance(self.backbone, TransformerBackbone):
            features = None
            features_pooled = self.backbone(x)  # [B, C]
        else:
            features = self.backbone(x)  # [B, C, H', W']
            # Global average pooling for classification tasks
            features_pooled = F.adaptive_avg_pool2d(features, 1).view(batch_size, -1)  # [B, C]

        # Main task: Fracture classification
        fracture_logits = self.fracture_head(features_pooled)  # [B, 1]

        outputs = {'fracture': fracture_logits}

        # Auxiliary task 1: Bleeding segmentation
        if self.use_bleeding:
            if features is None:
                raise ValueError("Bleeding task requires spatial features; disable for transformer backbones.")
            bleeding_logits = self.bleeding_head(features)  # [B, 1, H', W']
            # Upsample to input size
            bleeding_logits = F.interpolate(
                bleeding_logits,
                size=x.shape[-2:],
                mode='bilinear',
                align_corners=False
            )
            outputs['bleeding_mask'] = bleeding_logits

        # Auxiliary task 2: Parenchymal segmentation
        if self.use_parenchymal:
            if features is None:
                raise ValueError("Parenchymal task requires spatial features; disable for transformer backbones.")
            parenchymal_logits = self.parenchymal_head(features)  # [B, 1, H', W']
            # Upsample to input size
            parenchymal_logits = F.interpolate(
                parenchymal_logits,
                size=x.shape[-2:],
                mode='bilinear',
                align_corners=False
            )
            outputs['parenchymal_mask'] = parenchymal_logits

        # Auxiliary task 3: Hemorrhage type classification
        if self.use_hemorrhage_type:
            hemorrhage_type_logits = self.hemorrhage_type_head(features_pooled)  # [B, num_types]
            outputs['hemorrhage_type'] = hemorrhage_type_logits

        return outputs


class MultiTaskLoss(nn.Module):
    """
    Combined loss for multi-task learning

    Loss = w1 * L_fracture + w2 * L_bleeding + w3 * L_parenchymal + w4 * L_hemorrhage_type
    """

    def __init__(
        self,
        fracture_weight: float = 1.0,
        bleeding_weight: float = 0.5,
        parenchymal_weight: float = 0.3,
        hemorrhage_type_weight: float = 0.2,
        use_bleeding: bool = True,
        use_parenchymal: bool = True,
        use_hemorrhage_type: bool = True,
    ):
        super().__init__()

        self.fracture_weight = fracture_weight
        self.bleeding_weight = bleeding_weight
        self.parenchymal_weight = parenchymal_weight
        self.hemorrhage_type_weight = hemorrhage_type_weight

        self.use_bleeding = use_bleeding
        self.use_parenchymal = use_parenchymal
        self.use_hemorrhage_type = use_hemorrhage_type

        # Loss functions
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.dice_loss = DiceLoss()

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Compute multi-task loss

        Args:
            outputs: Model predictions
            targets: Ground truth labels/masks

        Returns:
            Dictionary with individual losses and total loss
        """
        losses = {}

        # Main task: Fracture classification
        fracture_loss = self.bce_loss(
            outputs['fracture'].squeeze(),
            targets['fracture']
        )
        losses['fracture_loss'] = fracture_loss

        total_loss = self.fracture_weight * fracture_loss

        # Auxiliary task 1: Bleeding segmentation
        if self.use_bleeding and 'bleeding_mask' in outputs:
            bleeding_bce = self.bce_loss(
                outputs['bleeding_mask'],
                targets['bleeding_mask']
            )
            bleeding_dice = self.dice_loss(
                torch.sigmoid(outputs['bleeding_mask']),
                targets['bleeding_mask']
            )
            bleeding_loss = 0.5 * bleeding_bce + 0.5 * bleeding_dice

            losses['bleeding_loss'] = bleeding_loss
            total_loss += self.bleeding_weight * bleeding_loss

        # Auxiliary task 2: Parenchymal segmentation
        if self.use_parenchymal and 'parenchymal_mask' in outputs:
            parenchymal_bce = self.bce_loss(
                outputs['parenchymal_mask'],
                targets['parenchymal_mask']
            )
            parenchymal_dice = self.dice_loss(
                torch.sigmoid(outputs['parenchymal_mask']),
                targets['parenchymal_mask']
            )
            parenchymal_loss = 0.5 * parenchymal_bce + 0.5 * parenchymal_dice

            losses['parenchymal_loss'] = parenchymal_loss
            total_loss += self.parenchymal_weight * parenchymal_loss

        # Auxiliary task 3: Hemorrhage type classification
        if self.use_hemorrhage_type and 'hemorrhage_type' in outputs:
            hemorrhage_type_loss = self.bce_loss(
                outputs['hemorrhage_type'],
                targets['hemorrhage_type']
            )
            losses['hemorrhage_type_loss'] = hemorrhage_type_loss
            total_loss += self.hemorrhage_type_weight * hemorrhage_type_loss

        losses['total_loss'] = total_loss

        return losses


class DiceLoss(nn.Module):
    """Dice loss for segmentation"""

    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred: Predictions [B, 1, H, W] (sigmoid applied)
            target: Ground truth [B, 1, H, W]
        """
        pred = pred.contiguous().view(-1)
        target = target.contiguous().view(-1)

        intersection = (pred * target).sum()
        dice = (2.0 * intersection + self.smooth) / (pred.sum() + target.sum() + self.smooth)

        return 1.0 - dice


if __name__ == '__main__':
    # Test the model
    model = MultiTaskCTModel(
        backbone='resnet50',
        pretrained=False,
        in_channels=1,
        use_bleeding_task=True,
        use_parenchymal_task=True,
        use_hemorrhage_type_task=True,
    )

    # Dummy input
    x = torch.randn(2, 1, 512, 512)

    # Forward pass
    outputs = model(x)

    print("Model outputs:")
    for key, val in outputs.items():
        print(f"  {key}: {val.shape}")

    # Test loss
    targets = {
        'fracture': torch.randint(0, 2, (2,)).float(),
        'bleeding_mask': torch.randint(0, 2, (2, 1, 512, 512)).float(),
        'parenchymal_mask': torch.randint(0, 2, (2, 1, 512, 512)).float(),
        'hemorrhage_type': torch.randint(0, 2, (2, 6)).float(),
    }

    criterion = MultiTaskLoss()
    losses = criterion(outputs, targets)

    print("\nLosses:")
    for key, val in losses.items():
        print(f"  {key}: {val.item():.4f}")
