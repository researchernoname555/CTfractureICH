from __future__ import annotations

from typing import Optional, Sequence

import random
import torch
from PIL import Image, ImageFilter
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F


class NormalizeIf:
    def __init__(self, enabled: bool, mean: float, std: float) -> None:
        self.enabled = enabled
        self.mean = mean
        self.std = std

    def __call__(self, tensor):
        if not self.enabled:
            return tensor
        # Expand mean/std to match channel count if needed
        channels = tensor.shape[0]
        mean = [self.mean] * channels
        std = [self.std] * channels
        return transforms.functional.normalize(tensor, mean, std)


class StackedSliceTransform:
    def __init__(
        self,
        train: bool,
        img_size: int,
        normalize: bool,
        mean: float,
        std: float,
        rotation_deg: float,
        translate: float,
        scale_jitter: float,
        brightness: float,
        contrast: float,
        gamma_jitter: float,
        blur_prob: float,
        blur_sigma_min: float,
        blur_sigma_max: float,
        noise_prob: float,
        noise_std: float,
        neighbor_dropout_prob: float,
        horizontal_flip: bool,
    ) -> None:
        self.train = train
        self.img_size = img_size
        self.normalize = NormalizeIf(normalize, mean, std)
        self.rotation_deg = rotation_deg
        self.translate = translate
        self.scale_jitter = scale_jitter
        self.brightness = brightness
        self.contrast = contrast
        self.gamma_jitter = gamma_jitter
        self.blur_prob = blur_prob
        self.blur_sigma_min = blur_sigma_min
        self.blur_sigma_max = blur_sigma_max
        self.noise_prob = noise_prob
        self.noise_std = noise_std
        self.neighbor_dropout_prob = neighbor_dropout_prob
        self.horizontal_flip = horizontal_flip

    def _resize(self, img: Image.Image) -> Image.Image:
        return F.resize(img, [self.img_size, self.img_size], interpolation=InterpolationMode.BILINEAR)

    @staticmethod
    def _supports_photometric(img: Image.Image) -> bool:
        # Keep synthetic mask-like channels (LA/RGBA) unchanged.
        return img.mode in {"L", "RGB"}

    def _apply_color(self, img: Image.Image, brightness: Optional[float], contrast: Optional[float]) -> Image.Image:
        if not self._supports_photometric(img):
            return img
        if brightness is not None:
            img = F.adjust_brightness(img, brightness)
        if contrast is not None:
            img = F.adjust_contrast(img, contrast)
        return img

    def __call__(self, images: Sequence[Image.Image] | Image.Image) -> torch.Tensor:
        if isinstance(images, Image.Image):
            imgs = [images]
        else:
            imgs = list(images)

        # For 2.5D stacks, randomly replace neighbors with center slice to improve
        # robustness when adjacent slices are missing or weakly informative.
        if self.train and self.neighbor_dropout_prob > 0 and len(imgs) > 1:
            center_idx = len(imgs) // 2
            center_img = imgs[center_idx]
            for idx in range(len(imgs)):
                if idx == center_idx:
                    continue
                if random.random() < self.neighbor_dropout_prob:
                    imgs[idx] = center_img.copy()

        imgs = [self._resize(img) for img in imgs]

        angle = 0.0
        translations = (0.0, 0.0)
        scale = 1.0
        if self.train and (self.rotation_deg > 0 or self.translate > 0 or self.scale_jitter > 0):
            scale_ranges = None
            if self.scale_jitter > 0:
                lo = max(1e-3, 1.0 - self.scale_jitter)
                hi = max(lo, 1.0 + self.scale_jitter)
                scale_ranges = (lo, hi)
            angle, translations, scale, _ = transforms.RandomAffine.get_params(
                degrees=(-self.rotation_deg, self.rotation_deg),
                translate=(self.translate, self.translate) if self.translate > 0 else None,
                scale_ranges=scale_ranges,
                shears=None,
                img_size=[self.img_size, self.img_size],
            )

        do_flip = self.train and self.horizontal_flip and random.random() < 0.5
        brightness = None
        if self.train and self.brightness > 0:
            brightness = random.uniform(max(0.0, 1.0 - self.brightness), 1.0 + self.brightness)
        contrast = None
        if self.train and self.contrast > 0:
            contrast = random.uniform(max(0.0, 1.0 - self.contrast), 1.0 + self.contrast)
        gamma = None
        if self.train and self.gamma_jitter > 0:
            gamma = random.uniform(max(1e-3, 1.0 - self.gamma_jitter), 1.0 + self.gamma_jitter)
        do_blur = self.train and self.blur_prob > 0 and random.random() < self.blur_prob
        blur_sigma = 0.0
        if do_blur:
            sigma_min = max(0.0, self.blur_sigma_min)
            sigma_max = max(sigma_min, self.blur_sigma_max)
            blur_sigma = random.uniform(sigma_min, sigma_max)

        transformed = []
        for img in imgs:
            if self.train and (self.rotation_deg > 0 or self.translate > 0 or self.scale_jitter > 0):
                img = F.affine(
                    img,
                    angle=angle,
                    translate=(int(translations[0]), int(translations[1])),
                    scale=scale,
                    shear=[0.0, 0.0],
                )
            if do_flip:
                img = F.hflip(img)
            img = self._apply_color(img, brightness, contrast)
            if gamma is not None and self._supports_photometric(img):
                img = F.adjust_gamma(img, gamma)
            if do_blur and blur_sigma > 0 and self._supports_photometric(img):
                img = img.filter(ImageFilter.GaussianBlur(radius=blur_sigma))
            transformed.append(img)

        tensors = [F.to_tensor(img) for img in transformed]
        stacked = torch.cat(tensors, dim=0)

        if self.train and self.noise_prob > 0 and self.noise_std > 0 and random.random() < self.noise_prob:
            std = random.uniform(0.0, self.noise_std)
            if std > 0:
                stacked = (stacked + torch.randn_like(stacked) * std).clamp(0.0, 1.0)

        return self.normalize(stacked)


def build_transforms(
    train: bool,
    img_size: int,
    normalize: bool,
    mean: float,
    std: float,
    rotation_deg: float,
    translate: float,
    brightness: float = 0.0,
    contrast: float = 0.0,
    horizontal_flip: bool = False,
    scale_jitter: float = 0.0,
    gamma_jitter: float = 0.0,
    blur_prob: float = 0.0,
    blur_sigma_min: float = 0.1,
    blur_sigma_max: float = 0.6,
    noise_prob: float = 0.0,
    noise_std: float = 0.0,
    neighbor_dropout_prob: float = 0.0,
    stack_depth: Optional[int] = None,
):
    # Use one transform implementation for both single-slice and 2.5D stacks.
    # For 2.5D inputs, pass a list of PIL slices; for single-slice inputs, pass a PIL image.
    _ = stack_depth  # kept for API compatibility with existing call sites/configs
    return StackedSliceTransform(
        train=train,
        img_size=img_size,
        normalize=normalize,
        mean=mean,
        std=std,
        rotation_deg=rotation_deg,
        translate=translate,
        scale_jitter=scale_jitter,
        brightness=brightness,
        contrast=contrast,
        gamma_jitter=gamma_jitter,
        blur_prob=blur_prob,
        blur_sigma_min=blur_sigma_min,
        blur_sigma_max=blur_sigma_max,
        noise_prob=noise_prob,
        noise_std=noise_std,
        neighbor_dropout_prob=neighbor_dropout_prob,
        horizontal_flip=horizontal_flip,
    )
