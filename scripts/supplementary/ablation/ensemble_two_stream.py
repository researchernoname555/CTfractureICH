from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

# Ensure local src is importable when running as a script
sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.utils.metrics import aggregate_by_patient, compute_metrics, sweep_thresholds


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Ensemble two-stream predictions")
    p.add_argument("--runs", nargs="*", default=None, help="List of run directories")
    p.add_argument("--prefix", type=str, default=None, help="Glob prefix for run directories")
    p.add_argument("--split", type=str, default="test", choices=["test", "val"])
    p.add_argument("--threshold_from", type=str, default="val", choices=["val", "test"])
    p.add_argument("--patient_agg", type=str, default="max", choices=["max", "mean"])
    p.add_argument("--threshold_min", type=float, default=0.05)
    p.add_argument("--threshold_max", type=float, default=0.95)
    p.add_argument("--threshold_step", type=float, default=0.01)
    p.add_argument("--out", type=str, default="outputs/ensemble_predictions_test.csv")
    p.add_argument("--strict", action="store_true", help="Fail if any run is missing predictions")
    return p.parse_args()


def _load_preds(run_dir: Path, split: str) -> pd.DataFrame:
    path = run_dir / f"predictions_{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    df = pd.read_csv(path)
    return df


def _merge_preds(runs: List[Path], split: str) -> pd.DataFrame:
    base = _load_preds(runs[0], split)
    base = base.rename(columns={"prob": "prob_0", "logit": "logit_0"})
    for idx, run in enumerate(runs[1:], start=1):
        df = _load_preds(run, split)
        df = df.rename(columns={"prob": f"prob_{idx}", "logit": f"logit_{idx}"})
        base = base.merge(df[["PatientNumber", "SliceNumber", f"prob_{idx}", f"logit_{idx}"]],
                          on=["PatientNumber", "SliceNumber"], how="inner")
    prob_cols = [c for c in base.columns if c.startswith("prob_")]
    base["prob_ens"] = base[prob_cols].mean(axis=1)
    return base


def _filter_runs(runs: List[Path], splits: List[str], strict: bool) -> List[Path]:
    valid = []
    for run in runs:
        missing = []
        for split in splits:
            if not (run / f"predictions_{split}.csv").exists():
                missing.append(split)
        if missing:
            if strict:
                raise FileNotFoundError(f"Missing predictions_{','.join(missing)}.csv in {run}")
            print(f"WARNING: skipping {run} (missing {','.join(missing)})", file=sys.stderr)
            continue
        valid.append(run)
    return valid


def main() -> None:
    args = parse_args()
    if args.runs:
        run_dirs = [Path(r) for r in args.runs]
    else:
        if not args.prefix:
            raise ValueError("Provide --runs or --prefix")
        run_dirs = sorted(Path(".").glob(args.prefix + "*"))
    run_dirs = _filter_runs(run_dirs, ["val", "test"], args.strict)
    if len(run_dirs) < 2:
        raise ValueError("Need at least 2 runs for ensemble")

    val_df = _merge_preds(run_dirs, "val")
    test_df = _merge_preds(run_dirs, "test")

    thresholds = np.arange(args.threshold_min, args.threshold_max + 1e-9, args.threshold_step)

    # choose threshold on val
    best = sweep_thresholds(val_df["Fracture_Yes_No"].values, val_df["prob_ens"].values, thresholds)
    # patient-level threshold
    pt_true, pt_prob, _ = aggregate_by_patient(
        val_df["Fracture_Yes_No"].values,
        val_df["prob_ens"].values,
        val_df["PatientNumber"].values,
        agg=args.patient_agg,
    )
    best_pt = sweep_thresholds(pt_true, pt_prob, thresholds)

    print("Best threshold (slice-level):", best)
    print("Best threshold (patient-level):", best_pt)

    thr = best_pt["threshold"]
    # evaluate on test
    slice_metrics = compute_metrics(test_df["Fracture_Yes_No"].values, test_df["prob_ens"].values, thr)
    pt_true, pt_prob, _ = aggregate_by_patient(
        test_df["Fracture_Yes_No"].values,
        test_df["prob_ens"].values,
        test_df["PatientNumber"].values,
        agg=args.patient_agg,
    )
    patient_metrics = compute_metrics(pt_true, pt_prob, thr)

    print("Test slice-level metrics:", slice_metrics)
    print("Test patient-level metrics:", patient_metrics)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    test_df.to_csv(out_path, index=False)
    print(f"Saved ensemble predictions to {out_path}")


if __name__ == "__main__":
    main()
