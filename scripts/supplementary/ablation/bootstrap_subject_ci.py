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


def _summarize(values: np.ndarray, alpha: float = 0.05) -> Dict[str, float]:
    v = values.astype(float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return {"mean": float("nan"), "std": float("nan"), "lo": float("nan"), "hi": float("nan")}
    lo = float(np.percentile(v, 100 * (alpha / 2)))
    hi = float(np.percentile(v, 100 * (1 - alpha / 2)))
    return {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0, "lo": lo, "hi": hi}


def _topk_mean(a: np.ndarray, k: int) -> float:
    if a.size == 0:
        return float("nan")
    kk = min(int(k), int(a.size))
    return float(np.sort(a)[-kk:].mean())


def main() -> None:
    parser = argparse.ArgumentParser(description="Subject-level bootstrap CI from per-slice predictions.")
    parser.add_argument("--run_dir", type=str, required=True)
    parser.add_argument("--pred_csv", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.05, help="Alpha for (1-alpha) CI, default 0.05 -> 95% CI")
    parser.add_argument("--topk", type=str, default="3,5")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    pred_path = Path(args.pred_csv) if args.pred_csv else (run_dir / "predictions_test.csv")
    if not pred_path.exists():
        raise FileNotFoundError(pred_path)

    df = pd.read_csv(pred_path)
    if "PatientNumber" not in df.columns or "label" not in df.columns or "prob" not in df.columns:
        raise ValueError("predictions CSV must have PatientNumber, label, prob columns")

    thr = _load_threshold(run_dir, args.threshold)
    patients = df["PatientNumber"].unique().tolist()
    if len(patients) == 0:
        raise ValueError("No patients found in predictions CSV")

    rng = np.random.default_rng(int(args.seed))

    topk_vals: List[int] = []
    if str(args.topk).strip():
        for part in str(args.topk).split(","):
            part = part.strip()
            if part:
                topk_vals.append(int(part))

    # Precompute per-patient arrays to make bootstrap cheap.
    by_patient = {}
    for pid, sub in df.groupby("PatientNumber"):
        y = sub["label"].values.astype(float)
        p = sub["prob"].values.astype(float)
        by_patient[pid] = {
            "slice_y": y,
            "slice_p": p,
            "scan_y": float(np.max(y)) if y.size else float("nan"),
            "scan_p_max": float(np.max(p)) if p.size else float("nan"),
            "scan_p_mean": float(np.mean(p)) if p.size else float("nan"),
            "scan_p_topk": {k: _topk_mean(p, k) for k in topk_vals},
            "fp_slices": int(((y == 0) & (p >= thr)).sum()),
            "neg_slices": int((y == 0).sum()),
        }

    # Bootstrap distributions
    slice_dist: Dict[str, List[float]] = {k: [] for k in ["accuracy", "precision", "recall", "specificity", "f2", "roc_auc", "pr_auc"]}
    scan_dist: Dict[str, Dict[str, List[float]]] = {}
    for agg in ["max", "mean"] + [f"top{k}_mean" for k in topk_vals]:
        scan_dist[agg] = {k: [] for k in ["accuracy", "precision", "recall", "specificity", "f2", "roc_auc", "pr_auc"]}

    fp_slices_dist: List[float] = []

    for _ in range(int(args.n_boot)):
        sampled = rng.choice(patients, size=len(patients), replace=True)

        # Slice-level bootstrap: concatenate all slices for sampled patients (with repetition).
        ys = []
        ps = []
        for pid in sampled:
            ys.append(by_patient[pid]["slice_y"])
            ps.append(by_patient[pid]["slice_p"])
        yb = np.concatenate(ys).astype(float)
        pb = np.concatenate(ps).astype(float)
        m = compute_metrics(yb, pb, float(thr))
        a = compute_auc(yb, pb)
        for k in ["accuracy", "precision", "recall", "specificity", "f2"]:
            slice_dist[k].append(float(m.get(k)))
        slice_dist["roc_auc"].append(float(a.get("roc_auc", float("nan"))))
        slice_dist["pr_auc"].append(float(a.get("pr_auc", float("nan"))))

        # Scan-level bootstrap: treat each sampled patient as a scan (duplicates allowed).
        scan_y = np.array([by_patient[pid]["scan_y"] for pid in sampled], dtype=float)
        scan_p_max = np.array([by_patient[pid]["scan_p_max"] for pid in sampled], dtype=float)
        scan_p_mean = np.array([by_patient[pid]["scan_p_mean"] for pid in sampled], dtype=float)

        def add_scan(agg: str, scan_p: np.ndarray) -> None:
            mm = compute_metrics(scan_y, scan_p, float(thr))
            aa = compute_auc(scan_y, scan_p)
            for kk in ["accuracy", "precision", "recall", "specificity", "f2"]:
                scan_dist[agg][kk].append(float(mm.get(kk)))
            scan_dist[agg]["roc_auc"].append(float(aa.get("roc_auc", float("nan"))))
            scan_dist[agg]["pr_auc"].append(float(aa.get("pr_auc", float("nan"))))

        add_scan("max", scan_p_max)
        add_scan("mean", scan_p_mean)
        for k in topk_vals:
            scan_p_topk = np.array([by_patient[pid]["scan_p_topk"][k] for pid in sampled], dtype=float)
            add_scan(f"top{k}_mean", scan_p_topk)

        # False-positive slices per scan: average FP slices across sampled scans.
        fps = np.array([by_patient[pid]["fp_slices"] for pid in sampled], dtype=float)
        fp_slices_dist.append(float(np.mean(fps)))

    out: Dict[str, Any] = {
        "pred_path": str(pred_path),
        "threshold": float(thr),
        "n_patients": int(len(patients)),
        "n_boot": int(args.n_boot),
        "alpha": float(args.alpha),
        "slice_level": {k: _summarize(np.array(v), alpha=float(args.alpha)) for k, v in slice_dist.items()},
        "scan_level": {
            agg: {k: _summarize(np.array(v), alpha=float(args.alpha)) for k, v in metrics.items()}
            for agg, metrics in scan_dist.items()
        },
        "false_positive_slices_per_scan": {
            "fp_slices_mean": _summarize(np.array(fp_slices_dist), alpha=float(args.alpha))
        },
    }

    out_path = run_dir / "bootstrap_subject_ci.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()

