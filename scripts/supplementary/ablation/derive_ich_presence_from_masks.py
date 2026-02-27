from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from PIL import Image


def _find_mask(mask_dir: Path, patient: int, slice_number: int, exts: Iterable[str]) -> Optional[Path]:
    pid = f"{patient:03d}"
    sn = f"{slice_number:03d}"
    stem = f"{pid}_{sn}"
    for ext in exts:
        p = mask_dir / pid / f"{stem}.{ext}"
        if p.exists():
            return p
    return None


def _mask_has_positive(mask_path: Path, threshold: int = 0) -> bool:
    img = Image.open(mask_path).convert("L")
    arr = np.asarray(img)
    return bool((arr > threshold).any())


def main() -> None:
    parser = argparse.ArgumentParser(description="Derive ICH present/absent per slice from ground-truth mask images.")
    parser.add_argument("--split_csv", type=str, required=True, help="CSV with PatientNumber, SliceNumber rows.")
    parser.add_argument(
        "--mask_root",
        type=str,
        required=True,
        help="Mask dataset root containing train/ and/or test/ subfolders with patient subdirs.",
    )
    parser.add_argument("--split", type=str, choices=["train", "test"], required=True)
    parser.add_argument("--exts", type=str, default="png,jpg,jpeg", help="Comma-separated mask file extensions to try.")
    parser.add_argument("--threshold", type=int, default=0, help="Pixel threshold for considering mask positive.")
    parser.add_argument("--out_csv", type=str, required=True, help="Output CSV path with ich_present column.")
    args = parser.parse_args()

    split_df = pd.read_csv(args.split_csv)
    for col in ["PatientNumber", "SliceNumber"]:
        if col not in split_df.columns:
            raise ValueError(f"split_csv missing required column: {col}")

    mask_root = Path(args.mask_root) / args.split
    exts = [e.strip().lstrip(".") for e in str(args.exts).split(",") if e.strip()]

    rows = []
    missing = 0
    for _, r in split_df.iterrows():
        p = int(r["PatientNumber"])
        s = int(r["SliceNumber"])
        mask_path = _find_mask(mask_root, p, s, exts)
        if mask_path is None:
            missing += 1
            ich = None
        else:
            ich = 1 if _mask_has_positive(mask_path, threshold=int(args.threshold)) else 0
        rows.append({"PatientNumber": p, "SliceNumber": s, "ich_present": ich})

    out = pd.DataFrame(rows)
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"Wrote {out_path} ({len(out)} rows). Missing masks: {missing}")


if __name__ == "__main__":
    main()

