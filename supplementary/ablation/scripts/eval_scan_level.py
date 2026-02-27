from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.utils.metrics import compute_auc, compute_metrics


def _load_threshold(run_dir: Path, override: float | None) -> float:
    if override is not None:
        return float(override)
    thr_path = run_dir / "threshold.json"
    if thr_path.exists():
        return float(json.loads(thr_path.read_text())["threshold"])
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        return float(json.loads(metrics_path.read_text())["best_threshold"])
    raise FileNotFoundError("No threshold found (threshold.json or metrics.json). Use --threshold.")


def _topk_mean(probs: np.ndarray, k: int) -> float:
    if probs.size == 0:
        return float("nan")
    kk = min(int(k), int(probs.size))
    # np.partition is faster, but probs are small here; keep it simple.
    return float(np.sort(probs)[-kk:].mean())


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan-/subject-level evaluation from per-slice predictions.")
    parser.add_argument("--run_dir", type=str, required=True, help="Run directory containing predictions_test.csv")
    parser.add_argument(
        "--pred_csv",
        type=str,
        default=None,
        help="Optional path to predictions CSV (defaults to <run_dir>/predictions_test.csv).",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Override threshold (default: from run_dir)")
    parser.add_argument("--topk", type=str, default="3,5", help="Comma-separated k for top-k mean aggregation.")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    pred_path = Path(args.pred_csv) if args.pred_csv else (run_dir / "predictions_test.csv")
    if not pred_path.exists():
        raise FileNotFoundError(pred_path)

    df = pd.read_csv(pred_path)
    if "PatientNumber" not in df.columns:
        raise ValueError("predictions CSV must have a PatientNumber column")
    if "label" not in df.columns or "prob" not in df.columns:
        raise ValueError("predictions CSV must have label and prob columns")

    thr = _load_threshold(run_dir, args.threshold)
    y = df["label"].values.astype(float)
    p = df["prob"].values.astype(float)

    # Slice-level metrics.
    slice_metrics: Dict[str, Any] = compute_metrics(y, p, float(thr))
    slice_metrics.update(compute_auc(y, p))

    # False-positive slices per scan at chosen operating point.
    y_pred = (p >= float(thr)).astype(int)
    df2 = df.copy()
    df2["pred"] = y_pred
    df2["is_fp"] = (df2["pred"] == 1) & (df2["label"] == 0)
    df2["is_neg"] = df2["label"] == 0
    fp_by_scan = (
        df2.groupby("PatientNumber")[["is_fp", "is_neg"]]
        .sum()
        .rename(columns={"is_fp": "fp_slices", "is_neg": "neg_slices"})
        .reset_index()
    )
    fp_by_scan["fp_rate"] = fp_by_scan.apply(
        lambda r: float(r["fp_slices"]) / float(r["neg_slices"]) if float(r["neg_slices"]) > 0 else 0.0, axis=1
    )

    def summarize(series: pd.Series) -> Dict[str, float]:
        s = series.astype(float).values
        if s.size == 0:
            return {}
        return {
            "mean": float(np.mean(s)),
            "median": float(np.median(s)),
            "max": float(np.max(s)),
            "p90": float(np.percentile(s, 90)),
            "p95": float(np.percentile(s, 95)),
        }

    fp_summary = {
        "fp_slices": summarize(fp_by_scan["fp_slices"]),
        "fp_rate": summarize(fp_by_scan["fp_rate"]),
    }

    # Patient-level label = any fracture slice in scan.
    scan_true = df2.groupby("PatientNumber")["label"].max().astype(float)

    # Patient-level aggregations.
    topk_vals: List[int] = []
    if str(args.topk).strip():
        for part in str(args.topk).split(","):
            part = part.strip()
            if not part:
                continue
            topk_vals.append(int(part))

    scan_aggs: Dict[str, Dict[str, Any]] = {}
    probs_by_scan = df2.groupby("PatientNumber")["prob"].apply(lambda s: s.values.astype(float))

    def eval_scan_probs(name: str, scan_prob: pd.Series) -> None:
        yt = scan_true.loc[scan_prob.index].values.astype(float)
        yp = scan_prob.values.astype(float)
        m = compute_metrics(yt, yp, float(thr))
        m.update(compute_auc(yt, yp))
        scan_aggs[name] = m

    eval_scan_probs("max", probs_by_scan.apply(lambda a: float(np.max(a)) if a.size else float("nan")))
    eval_scan_probs("mean", probs_by_scan.apply(lambda a: float(np.mean(a)) if a.size else float("nan")))
    for k in topk_vals:
        eval_scan_probs(f"top{k}_mean", probs_by_scan.apply(lambda a, kk=k: _topk_mean(a, kk)))

    out = {
        "pred_path": str(pred_path),
        "threshold": float(thr),
        "n_slices": int(len(df2)),
        "n_scans": int(df2["PatientNumber"].nunique()),
        "slice_level": slice_metrics,
        "scan_level": scan_aggs,
        "false_positive_slices_per_scan": fp_summary,
    }

    out_path = run_dir / "scan_level_eval.json"
    out_path.write_text(json.dumps(out, indent=2))

    # A small flat CSV for quick comparison across runs (scan-level only).
    rows = []
    for agg, m in scan_aggs.items():
        rows.append(
            {
                "agg": agg,
                "accuracy": m.get("accuracy"),
                "precision": m.get("precision"),
                "recall": m.get("recall"),
                "specificity": m.get("specificity"),
                "f2": m.get("f2"),
                "pr_auc": m.get("pr_auc"),
                "roc_auc": m.get("roc_auc"),
            }
        )
    pd.DataFrame(rows).to_csv(run_dir / "scan_level_eval.csv", index=False)
    fp_by_scan.to_csv(run_dir / "fp_slices_per_scan.csv", index=False)

    print(f"Wrote {out_path}, scan_level_eval.csv, fp_slices_per_scan.csv")
    print(
        f"Slice-level: F2={slice_metrics['f2']:.4f} | Sens={slice_metrics['recall']:.4f} | Spec={slice_metrics['specificity']:.4f}"
    )


if __name__ == "__main__":
    main()

