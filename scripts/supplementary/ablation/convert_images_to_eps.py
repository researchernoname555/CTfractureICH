from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def convert_image(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        fig = plt.figure(frameon=False)
        fig.set_size_inches(img.width / 100.0, img.height / 100.0)
        ax = plt.Axes(fig, [0.0, 0.0, 1.0, 1.0])
        ax.set_axis_off()
        fig.add_axes(ax)
        ax.imshow(img)
        fig.savefig(dst, format="eps", dpi=100, bbox_inches="tight", pad_inches=0)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert images to EPS, preserving folder structure.")
    parser.add_argument("--in_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, required=True)
    parser.add_argument("--exts", type=str, default=".png,.jpg,.jpeg")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    exts = {e.strip().lower() for e in args.exts.split(",") if e.strip()}

    if not in_dir.exists():
        raise FileNotFoundError(f"Input dir not found: {in_dir}")

    for src in in_dir.rglob("*"):
        if not src.is_file():
            continue
        if src.suffix.lower() not in exts:
            continue
        rel = src.relative_to(in_dir)
        dst = out_dir / rel.with_suffix(".eps")
        if dst.exists() and not args.overwrite:
            continue
        convert_image(src, dst)

    print(f"Converted images to EPS in {out_dir}")


if __name__ == "__main__":
    main()
