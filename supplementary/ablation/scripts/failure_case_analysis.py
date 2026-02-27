from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.metrics import compute_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Failure case analysis (FP/FN) with GradCAM links")
    parser.add_argument("--predictions", type=str, required=True)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--threshold_from", type=str, default=None, help="Val predictions to optimize threshold")
    parser.add_argument("--threshold_metric", type=str, default="f2", choices=["f1", "f2", "accuracy"])
    parser.add_argument("--patient_col", type=str, default="PatientNumber")
    parser.add_argument("--slice_col", type=str, default="SliceNumber")
    parser.add_argument("--label_col", type=str, default="Fracture_Yes_No")
    parser.add_argument("--prob_col", type=str, default="prob")
    parser.add_argument("--overlays_root", type=str, default=None, help="Root of gradcam_overlays")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--out_dir", type=str, default="outputs/failure_cases")
    parser.add_argument("--top_k", type=int, default=0, help="Top K FP/FN to keep (0 = all)")
    return parser.parse_args()


def _select_threshold(df: pd.DataFrame, metric: str) -> float:
    best_thr = 0.5
    best_score = -1.0
    y_true = df["label"].values.astype(float)
    y_prob = df["prob"].values.astype(float)
    for thr in np.arange(0.05, 0.96, 0.01):
        m = compute_metrics(y_true, y_prob, thr)
        score = m.get(metric, 0.0)
        if score > best_score:
            best_score = score
            best_thr = float(thr)
    return best_thr


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.predictions)

    # Normalize column names for internal use
    df = df.rename(
        columns={
            args.patient_col: "patient",
            args.slice_col: "slice",
            args.label_col: "label",
        }
    )

    if args.prob_col not in df.columns:
        raise ValueError(f"Missing probability column: {args.prob_col}")
    df["prob"] = df[args.prob_col].astype(float)
    df["label"] = df["label"].astype(int)

    threshold = args.threshold
    if threshold is None and args.threshold_from:
        df_val = pd.read_csv(args.threshold_from).rename(
            columns={
                args.label_col: "label",
                args.prob_col: "prob",
            }
        )
        threshold = _select_threshold(df_val[["label", "prob"]], args.threshold_metric)
    if threshold is None:
        threshold = 0.5

    df["pred"] = (df["prob"] >= threshold).astype(int)
    df["case"] = "TN"
    df.loc[(df["pred"] == 1) & (df["label"] == 1), "case"] = "TP"
    df.loc[(df["pred"] == 1) & (df["label"] == 0), "case"] = "FP"
    df.loc[(df["pred"] == 0) & (df["label"] == 1), "case"] = "FN"

    fp = df[df["case"] == "FP"].copy()
    fn = df[df["case"] == "FN"].copy()

    if args.top_k and args.top_k > 0:
        fp = fp.sort_values("prob", ascending=False).head(args.top_k)
        fn = fn.sort_values("prob", ascending=True).head(args.top_k)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    overlays_root = Path(args.overlays_root) if args.overlays_root else None
    rows = []
    for subset, name in [(fp, "FP"), (fn, "FN")]:
        for _, row in subset.iterrows():
            overlay_path = ""
            if overlays_root:
                overlay = overlays_root / args.split / str(int(row["patient"])) / f"{int(row['slice'])}.jpg"
                if overlay.exists():
                    overlay_path = str(overlay)
                    dest_dir = out_dir / name
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    dest_path = dest_dir / f"{int(row['patient'])}_{int(row['slice'])}.jpg"
                    shutil.copy2(overlay, dest_path)
            rows.append(
                {
                    "patient": int(row["patient"]),
                    "slice": int(row["slice"]),
                    "label": int(row["label"]),
                    "prob": float(row["prob"]),
                    "pred": int(row["pred"]),
                    "case": name,
                    "overlay_path": overlay_path,
                }
            )

    out_csv = out_dir / f"failure_cases_{args.split}.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved failure cases to {out_csv}")
    print(f"Threshold used: {threshold:.3f}")
    print(f"FP count: {len(fp)} | FN count: {len(fn)}")


if __name__ == "__main__":
    main()
