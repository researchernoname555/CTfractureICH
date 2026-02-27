from __future__ import annotations

from typing import Tuple

import numpy as np
from PIL import Image, ImageFilter
from matplotlib import cm


def _normalize_heatmap(
    heatmap: np.ndarray,
    p_low: float = 10.0,
    p_high: float = 90.0,
    gamma: float = 1.0,
    min_value: float = 0.0,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    heatmap = heatmap.astype("float32")
    if heatmap.size == 0:
        return heatmap
    values = heatmap
    if mask is not None:
        masked = heatmap[mask > 0]
        if masked.size > 0:
            values = masked
    low = float(np.percentile(values, p_low))
    high = float(np.percentile(values, p_high))
    if high <= low:
        low = float(values.min())
        high = float(values.max())
    heatmap = np.clip(heatmap, low, high)
    heatmap = heatmap - heatmap.min()
    denom = heatmap.max() + 1e-8
    if denom > 0:
        heatmap = heatmap / denom
    if gamma and gamma != 1.0:
        heatmap = np.power(heatmap, gamma)
    if min_value > 0:
        heatmap = np.where(heatmap >= min_value, heatmap, 0.0)
    return heatmap


def heatmap_to_rgb(
    heatmap: np.ndarray,
    colormap: str = "jet",
    p_low: float = 10.0,
    p_high: float = 90.0,
    gamma: float = 1.0,
    min_value: float = 0.0,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    heatmap = _normalize_heatmap(
        heatmap,
        p_low=p_low,
        p_high=p_high,
        gamma=gamma,
        min_value=min_value,
        mask=mask,
    )
    cmap = cm.get_cmap(colormap)
    colored = cmap(heatmap)[..., :3]
    return (colored * 255).astype("uint8")


def overlay_heatmap_on_image(
    image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.35,
    colormap: str = "jet",
    p_low: float = 10.0,
    p_high: float = 90.0,
    gamma: float = 1.0,
    min_value: float = 0.0,
    blur: float = 0.0,
    mask_background: bool = False,
    mask_percentile: float = 5.0,
    mask_threshold: float | None = None,
    mask_blur: float = 0.0,
    border_crop: int = 0,
    use_mask_for_norm: bool = True,
) -> Image.Image:
    image = image.convert("RGB")
    w, h = image.size
    mask = None
    if mask_background:
        gray = np.array(image.convert("L"), dtype="float32")
        if mask_threshold is None:
            thr = float(np.percentile(gray, mask_percentile))
        else:
            thr = float(mask_threshold)
        mask = (gray > thr).astype("float32")
        if mask_blur and mask_blur > 0:
            mask_img = Image.fromarray((mask * 255).astype("uint8"))
            mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=float(mask_blur)))
            mask = np.array(mask_img, dtype="float32") / 255.0

    heatmap_img = Image.fromarray((heatmap * 255).astype("uint8"))
    if heatmap_img.size != (w, h):
        heatmap_img = heatmap_img.resize((w, h), resample=Image.BILINEAR)
    if blur and blur > 0:
        heatmap_img = heatmap_img.filter(ImageFilter.GaussianBlur(radius=float(blur)))
    heatmap_resized = np.array(heatmap_img, dtype="float32") / 255.0
    if border_crop and border_crop > 0:
        bc = int(border_crop)
        heatmap_resized[:bc, :] = 0.0
        heatmap_resized[-bc:, :] = 0.0
        heatmap_resized[:, :bc] = 0.0
        heatmap_resized[:, -bc:] = 0.0
        if mask is not None:
            mask[:bc, :] = 0.0
            mask[-bc:, :] = 0.0
            mask[:, :bc] = 0.0
            mask[:, -bc:] = 0.0
    if mask is not None:
        heatmap_resized = heatmap_resized * mask
    heatmap_rgb = heatmap_to_rgb(
        heatmap_resized,
        colormap=colormap,
        p_low=p_low,
        p_high=p_high,
        gamma=gamma,
        min_value=min_value,
        mask=mask if use_mask_for_norm else None,
    )
    base = np.array(image, dtype="float32")
    overlay = (1 - alpha) * base + alpha * heatmap_rgb.astype("float32")
    overlay = np.clip(overlay, 0, 255).astype("uint8")
    return Image.fromarray(overlay)
