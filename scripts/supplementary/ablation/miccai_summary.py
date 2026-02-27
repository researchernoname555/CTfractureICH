from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate MICCAI summary table (mean +/- std + p-values)")
    parser.add_argument("--cv_summary", type=str, required=True)
    parser.add_argument("--stat_json", type=str, required=True)
    parser.add_argument("--metrics", type=str, default="test_f2,test_roc_auc,test_pr_auc,test_accuracy,test_sensitivity,test_specificity")
    parser.add_argument("--out_csv", type=str, default="outputs/miccai_summary.csv")
    parser.add_argument("--out_md", type=str, default="outputs/miccai_summary.md")
    return parser.parse_args()


def _format_mean_std(mean: float, std: float) -> str:
    return f"{mean:.4f} +/- {std:.4f}"


def _p_value_for_metric(stat: Dict[str, object], metric: str) -> float | None:
    if "roc_auc" in metric and "delong_roc_auc" in stat:
        return float(stat["delong_roc_auc"]["p"])
    if "pr_auc" in metric and "wilcoxon_pr_auc" in stat:
        return float(stat["wilcoxon_pr_auc"]["p"])
    if "sensitivity" in metric and "mcnemar_sensitivity_p" in stat:
        return float(stat["mcnemar_sensitivity_p"])
    if "specificity" in metric and "mcnemar_specificity_p" in stat:
        return float(stat["mcnemar_specificity_p"])
    return None


def main() -> None:
    args = parse_args()
    cv_df = pd.read_csv(args.cv_summary)
    stat = json.loads(Path(args.stat_json).read_text())

    metrics: List[str] = [m.strip() for m in args.metrics.split(",") if m.strip()]

    rows = []
    for metric in metrics:
        sel = cv_df[cv_df["metric"] == metric]
        if sel.empty:
            continue
        mean = float(sel["mean"].iloc[0])
        std = float(sel["std"].iloc[0])
        p_val = _p_value_for_metric(stat, metric)
        rows.append(
            {
                "metric": metric,
                "cv_mean": mean,
                "cv_std": std,
                "cv_mean_std": _format_mean_std(mean, std),
                "p_value": p_val if p_val is not None else "",
            }
        )

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(rows)
    out_df.to_csv(out_csv, index=False)

    out_md = Path(args.out_md)
    if rows:
        out_md.write_text(out_df.to_markdown(index=False))

    print(f"Saved MICCAI summary to {out_csv} and {out_md}")


if __name__ == "__main__":
    main()
