from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize metrics across runs")
    parser.add_argument("--outputs", type=str, default="outputs")
    parser.add_argument("--out", type=str, default="outputs/summary.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.outputs)
    rows = []
    for metrics_path in out_dir.rglob("metrics.json"):
        run_dir = metrics_path.parent
        with metrics_path.open("r") as f:
            metrics = json.load(f)
        row = {
            "run": run_dir.name,
            "best_epoch": metrics.get("best_epoch"),
            "best_threshold": metrics.get("best_threshold"),
        }
        for split in ["val", "test"]:
            if split in metrics:
                for k in ["f2", "f1", "accuracy", "recall", "specificity", "roc_auc", "pr_auc", "brier"]:
                    if k in metrics[split]:
                        row[f"{split}_{k}"] = metrics[split][k]
        rows.append(row)

    if not rows:
        print(f"No metrics.json found under {out_dir}")
        return

    df = pd.DataFrame(rows)
    df = df.sort_values(by=["test_f2"], ascending=False, na_position="last")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved summary to {out_path}")


if __name__ == "__main__":
    main()
