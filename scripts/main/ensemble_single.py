from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.metrics import aggregate_by_patient, compute_auc, compute_brier, compute_metrics, sweep_thresholds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ensemble single-stream runs (average probabilities).")
    parser.add_argument("--outputs", type=str, default="outputs")
    parser.add_argument("--prefix", type=str, required=True)
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--patient_col", type=str, default="patient")
    parser.add_argument("--slice_col", type=str, default="slice")
    parser.add_argument("--label_col", type=str, default="label")
    parser.add_argument("--threshold_min", type=float, default=0.05)
    parser.add_argument("--threshold_max", type=float, default=0.95)
    parser.add_argument("--threshold_step", type=float, default=0.01)
    parser.add_argument("--out_dir", type=str, default=None)
    return parser.parse_args()


def _best_runs(outputs: Path, prefix: str, top_k: int) -> List[Path]:
    scored: List[Tuple[float, Path]] = []
    for run in sorted(outputs.glob(f"{prefix}_*")):
        if not run.is_dir() or run.name.startswith("ensemble_"):
            continue
        mpath = run / "metrics.json"
        if not mpath.exists():
            continue
        m = json.loads(mpath.read_text())
        f2 = m.get("patient_level", {}).get("val", {}).get("max", {}).get("f2")
        if f2 is None:
            f2 = m.get("val", {}).get("f2")
        if f2 is None:
            continue
        scored.append((float(f2), run))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [p for _, p in scored[:top_k]]


def _load_pred(path: Path, patient_col: str, slice_col: str, label_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if patient_col not in df.columns and "PatientNumber" in df.columns:
        df[patient_col] = df["PatientNumber"]
    if slice_col not in df.columns and "SliceNumber" in df.columns:
        df[slice_col] = df["SliceNumber"]
    if label_col not in df.columns and "label" in df.columns:
        df[label_col] = df["label"]
    return df[[patient_col, slice_col, label_col, "prob"]].copy()


def _merge(runs: List[Path], split: str, args: argparse.Namespace) -> pd.DataFrame:
    merged = None
    keys = [args.patient_col, args.slice_col, args.label_col]
    for idx, run in enumerate(runs):
        p = run / f"predictions_{split}.csv"
        if not p.exists():
            raise FileNotFoundError(p)
        df = _load_pred(p, args.patient_col, args.slice_col, args.label_col)
        df = df.rename(columns={"prob": f"prob_{idx}"})
        merged = df if merged is None else merged.merge(df, on=keys, how="inner")
    if merged is None:
        raise ValueError("no predictions")
    prob_cols = [c for c in merged.columns if c.startswith("prob_")]
    merged["prob"] = merged[prob_cols].mean(axis=1)
    return merged[keys + ["prob"]]


def main() -> None:
    args = parse_args()
    outputs = Path(args.outputs)
    out_dir = Path(args.out_dir) if args.out_dir else outputs / f"ensemble_{args.prefix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = _best_runs(outputs, args.prefix, args.top_k)
    if not runs:
        raise SystemExit(f"No runs found for prefix: {args.prefix}")

    ens_val = _merge(runs, "val", args)
    ens_test = _merge(runs, "test", args)

    thresholds = np.arange(args.threshold_min, args.threshold_max + 1e-9, args.threshold_step)
    y_val = ens_val[args.label_col].values.astype(np.float32)
    p_val = ens_val["prob"].values.astype(np.float32)
    best = sweep_thresholds(y_val, p_val, thresholds)

    thr = float(best["threshold"])
    y_test = ens_test[args.label_col].values.astype(np.float32)
    p_test = ens_test["prob"].values.astype(np.float32)

    val_metrics = compute_metrics(y_val, p_val, thr)
    val_metrics.update(compute_auc(y_val, p_val))
    val_metrics["brier"] = compute_brier(y_val, p_val)
    test_metrics = compute_metrics(y_test, p_test, thr)
    test_metrics.update(compute_auc(y_test, p_test))
    test_metrics["brier"] = compute_brier(y_test, p_test)

    payload = {
        "runs": [r.name for r in runs],
        "best_threshold": thr,
        "val": val_metrics,
        "test": test_metrics,
    }
    ens_val.to_csv(out_dir / "predictions_val.csv", index=False)
    ens_test.to_csv(out_dir / "predictions_test.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2))
    (out_dir / "runs_used.txt").write_text("\n".join(payload["runs"]))
    print(f"saved ensemble outputs to {out_dir}")


if __name__ == "__main__":
    main()
