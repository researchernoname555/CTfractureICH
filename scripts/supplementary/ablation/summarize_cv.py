from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize CV metrics (mean +/- std)")
    parser.add_argument("--outputs", type=str, default="outputs", help="Outputs root")
    parser.add_argument("--prefix", type=str, default="cv_fold", help="Run name prefix")
    parser.add_argument("--out", type=str, default="outputs/cv_summary.csv")
    return parser.parse_args()


def flatten_metrics(run_name: str, metrics: dict) -> dict:
    row = {"run": run_name}
    for split in ["val", "test"]:
        if split in metrics:
            for k, v in metrics[split].items():
                if isinstance(v, (int, float)):
                    row[f"{split}_{k}"] = v
    patient = metrics.get("patient_level", {})
    for split in ["val", "test"]:
        for agg, agg_metrics in patient.get(split, {}).items():
            for k, v in agg_metrics.items():
                if isinstance(v, (int, float)):
                    row[f"{split}_patient_{agg}_{k}"] = v
    return row


def main() -> None:
    args = parse_args()
    outputs_root = Path(args.outputs)
    runs = sorted(outputs_root.glob(f"{args.prefix}*"))
    rows = []
    for run in runs:
        metrics_path = run / "metrics.json"
        if not metrics_path.exists():
            continue
        metrics = json.loads(metrics_path.read_text())
        rows.append(flatten_metrics(run.name, metrics))

    if not rows:
        raise SystemExit("No CV runs found.")

    df = pd.DataFrame(rows)
    summary = []
    numeric_cols = [c for c in df.columns if c != "run"]
    for col in numeric_cols:
        vals = df[col].dropna().astype(float).values
        if vals.size == 0:
            continue
        summary.append(
            {
                "metric": col,
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
                "n_folds": int(vals.size),
            }
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(out_path, index=False)
    print(f"Saved CV summary to {out_path}")


if __name__ == "__main__":
    main()
