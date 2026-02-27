from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

from src.utils.metrics import aggregate_by_patient, compute_auc, compute_brier, compute_metrics, sigmoid, sweep_thresholds


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ensemble single-stream runs (average probabilities).")
    parser.add_argument("--outputs", type=str, default="outputs")
    parser.add_argument("--prefix", type=str, required=True, help="Run prefix, e.g. benchmark_swin_t_2p5d5_raw_splitv2")
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--patient_col", type=str, default="patient")
    parser.add_argument("--slice_col", type=str, default="slice")
    parser.add_argument("--label_col", type=str, default="label")
    parser.add_argument("--prob_col", type=str, default="prob")
    parser.add_argument("--logit_col", type=str, default="logit")
    parser.add_argument("--threshold_min", type=float, default=0.05)
    parser.add_argument("--threshold_max", type=float, default=0.95)
    parser.add_argument("--threshold_step", type=float, default=0.01)
    parser.add_argument("--threshold_patient", action="store_true")
    parser.add_argument("--threshold_patient_agg", type=str, default="max")
    parser.add_argument("--out_dir", type=str, default=None)
    return parser.parse_args()


def _load_preds(path: Path, patient_col: str, slice_col: str, label_col: str, prob_col: str, logit_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if patient_col not in df and "PatientNumber" in df:
        df[patient_col] = df["PatientNumber"]
    if slice_col not in df and "SliceNumber" in df:
        df[slice_col] = df["SliceNumber"]
    if label_col not in df:
        if "label" in df:
            df[label_col] = df["label"]
        elif "Fracture_Yes_No" in df:
            df[label_col] = df["Fracture_Yes_No"]
    if prob_col not in df:
        if logit_col in df:
            df[prob_col] = sigmoid(df[logit_col].values)
        else:
            raise ValueError(f"Missing {prob_col} and {logit_col} in {path}")
    return df[[patient_col, slice_col, label_col, prob_col, logit_col] if logit_col in df else [patient_col, slice_col, label_col, prob_col]]


def _best_runs(outputs: Path, prefix: str, top_k: int) -> List[Path]:
    runs: List[Tuple[float, Path]] = []
    candidates = list(outputs.glob(f"{prefix}_s*"))
    if not candidates:
        candidates = list(outputs.glob(f"{prefix}_*"))
    for run in candidates:
        if run.name.startswith("ensemble_"):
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
        runs.append((float(f2), run))
    runs.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in runs[:top_k]]


def _merge_runs(runs: List[Path], split: str, args: argparse.Namespace) -> pd.DataFrame:
    merged = None
    for idx, run in enumerate(runs):
        pred_path = run / f"predictions_{split}.csv"
        if not pred_path.exists():
            raise FileNotFoundError(f"Missing {pred_path}")
        df = _load_preds(pred_path, args.patient_col, args.slice_col, args.label_col, args.prob_col, args.logit_col)
        df = df.rename(columns={
            args.prob_col: f"prob_{idx}",
            args.logit_col: f"logit_{idx}",
        })
        keys = [args.patient_col, args.slice_col, args.label_col]
        merged = df if merged is None else merged.merge(df, on=keys, how="inner")
    if merged is None:
        raise ValueError("No runs merged")
    return merged


def _ensemble_df(merged: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    prob_cols = [c for c in merged.columns if c.startswith("prob_")]
    logit_cols = [c for c in merged.columns if c.startswith("logit_")]
    merged["prob"] = merged[prob_cols].mean(axis=1)
    if logit_cols:
        merged["logit"] = merged[logit_cols].mean(axis=1)
    else:
        eps = 1e-6
        p = merged["prob"].clip(eps, 1 - eps)
        merged["logit"] = np.log(p / (1 - p))
    return merged[[args.patient_col, args.slice_col, args.label_col, "logit", "prob"]]


def main() -> None:
    args = parse_args()
    outputs = Path(args.outputs)
    out_dir = Path(args.out_dir) if args.out_dir else outputs / f"ensemble_{args.prefix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = _best_runs(outputs, args.prefix, args.top_k)
    if not runs:
        raise SystemExit(f"No runs found for prefix {args.prefix}")

    merged_val = _merge_runs(runs, "val", args)
    merged_test = _merge_runs(runs, "test", args)
    ens_val = _ensemble_df(merged_val, args)
    ens_test = _ensemble_df(merged_test, args)

    thresholds = np.arange(args.threshold_min, args.threshold_max + 1e-9, args.threshold_step)
    y_val = ens_val[args.label_col].values.astype(np.float32)
    p_val = ens_val["prob"].values.astype(np.float32)

    if args.threshold_patient:
        val_patient_ids = ens_val[args.patient_col].values
        pt_true, pt_prob, _ = aggregate_by_patient(y_val, p_val, val_patient_ids, agg=args.threshold_patient_agg)
        best = sweep_thresholds(pt_true, pt_prob, thresholds)
    else:
        best = sweep_thresholds(y_val, p_val, thresholds)

    best_thr = best["threshold"]
    y_test = ens_test[args.label_col].values.astype(np.float32)
    p_test = ens_test["prob"].values.astype(np.float32)

    val_metrics = compute_metrics(y_val, p_val, best_thr)
    val_metrics.update(compute_auc(y_val, p_val))
    val_metrics["brier"] = compute_brier(y_val, p_val)
    test_metrics = compute_metrics(y_test, p_test, best_thr)
    test_metrics.update(compute_auc(y_test, p_test))
    test_metrics["brier"] = compute_brier(y_test, p_test)

    metrics = {
        "runs": [r.name for r in runs],
        "best_threshold": best_thr,
        "val": val_metrics,
        "test": test_metrics,
    }

    ens_val.to_csv(out_dir / "predictions_val.csv", index=False)
    ens_test.to_csv(out_dir / "predictions_test.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (out_dir / "runs_used.txt").write_text("\n".join(r.name for r in runs))
    print(f"Saved ensemble predictions and metrics to {out_dir}")


if __name__ == "__main__":
    main()
