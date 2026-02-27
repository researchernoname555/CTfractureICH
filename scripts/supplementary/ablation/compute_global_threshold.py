from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.metrics import sweep_thresholds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute global threshold from multiple val predictions.")
    parser.add_argument("--inputs", type=str, required=True, help="Root directory containing predictions_val.csv files.")
    parser.add_argument(
        "--glob",
        type=str,
        default="ensemble_*_tta/predictions_val.csv",
        help="Glob pattern under inputs to collect val predictions.",
    )
    parser.add_argument("--label_col", type=str, default="label")
    parser.add_argument("--prob_col", type=str, default="prob")
    parser.add_argument("--threshold_min", type=float, default=0.05)
    parser.add_argument("--threshold_max", type=float, default=0.95)
    parser.add_argument("--threshold_step", type=float, default=0.01)
    parser.add_argument("--out", type=str, default=None, help="Optional path to write threshold.json")
    return parser.parse_args()


def _load_preds(path: Path, label_col: str, prob_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if label_col not in df:
        if "label" in df:
            df[label_col] = df["label"]
        elif "Fracture_Yes_No" in df:
            df[label_col] = df["Fracture_Yes_No"]
    if prob_col not in df:
        raise ValueError(f"Missing {prob_col} in {path}")
    return df[[label_col, prob_col]]


def main() -> None:
    args = parse_args()
    inputs = Path(args.inputs)
    paths = sorted(inputs.glob(args.glob))
    if not paths:
        raise SystemExit(f"No val predictions found under {inputs} with glob {args.glob}")

    dfs = []
    for p in paths:
        dfs.append(_load_preds(p, args.label_col, args.prob_col))
    all_df = pd.concat(dfs, ignore_index=True)

    y = all_df[args.label_col].values.astype(np.float32)
    p = all_df[args.prob_col].values.astype(np.float32)

    thresholds = np.arange(args.threshold_min, args.threshold_max + 1e-9, args.threshold_step)
    best = sweep_thresholds(y, p, thresholds)

    out_path = Path(args.out) if args.out else None
    if out_path:
        out_path.write_text(
            f'{{"threshold": {best["threshold"]:.6f}, "f2": {best["f2"]:.6f}}}'
        )

    print(f"GLOBAL_THRESHOLD={best['threshold']:.6f} | F2={best['f2']:.6f}")


if __name__ == "__main__":
    main()
