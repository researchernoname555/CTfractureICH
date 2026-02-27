from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

from src.data.image_resolver import resolve_slice_path
from src.utils.io import ensure_dir
from src.utils.visualize import overlay_heatmap_on_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Overlay Grad-CAM heatmaps onto images")
    parser.add_argument("--heatmaps", type=str, required=True, help="Root of gradcam_arrays/<split>")
    parser.add_argument("--src_root", type=str, required=True, help="Source dataset split root")
    parser.add_argument("--out_root", type=str, required=True, help="Output root for overlays")
    parser.add_argument("--colormap", type=str, default="jet")
    parser.add_argument("--alpha", type=float, default=0.35)
    parser.add_argument("--p_low", type=float, default=10.0)
    parser.add_argument("--p_high", type=float, default=90.0)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--min_value", type=float, default=0.0)
    parser.add_argument("--blur", type=float, default=0.0)
    parser.add_argument("--mask_background", action="store_true")
    parser.add_argument("--mask_percentile", type=float, default=5.0)
    parser.add_argument("--mask_threshold", type=float, default=None)
    parser.add_argument("--mask_blur", type=float, default=0.0)
    parser.add_argument("--border_crop", type=int, default=0)
    parser.add_argument("--use_mask_for_norm", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    heatmaps_root = Path(args.heatmaps)
    src_root = Path(args.src_root)
    out_root = Path(args.out_root)

    heatmap_files = sorted(heatmaps_root.rglob("*.npy"))
    if not heatmap_files:
        raise FileNotFoundError(f"No heatmaps found under {heatmaps_root}")

    for hm_path in tqdm(heatmap_files):
        rel = hm_path.relative_to(heatmaps_root)
        if len(rel.parts) < 2:
            continue
        patient = int(rel.parts[-2])
        slice_number = int(hm_path.stem)

        image_path = resolve_slice_path(src_root, patient, slice_number)
        image = Image.open(image_path).convert("L")
        heatmap = np.load(hm_path).astype("float32")
        overlay = overlay_heatmap_on_image(
            image,
            heatmap,
            alpha=args.alpha,
            colormap=args.colormap,
            p_low=args.p_low,
            p_high=args.p_high,
            gamma=args.gamma,
            min_value=args.min_value,
            blur=args.blur,
            mask_background=args.mask_background,
            mask_percentile=args.mask_percentile,
            mask_threshold=args.mask_threshold,
            mask_blur=args.mask_blur,
            border_crop=args.border_crop,
            use_mask_for_norm=args.use_mask_for_norm,
        )

        out_dir = out_root / str(patient)
        ensure_dir(out_dir)
        overlay.save(out_dir / f"{slice_number}.jpg")


if __name__ == "__main__":
    main()
