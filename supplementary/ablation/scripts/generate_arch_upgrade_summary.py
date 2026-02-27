from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


def _md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(no runs found)_"
    cols = list(df.columns)
    lines = []
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for _, row in df.iterrows():
        vals = []
        for v in row.values.tolist():
            if pd.isna(v):
                vals.append("")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


DATASET_TAGS = ("raw", "ppc", "ich")


def _infer_dataset(run: str) -> Optional[str]:
    for tag in DATASET_TAGS:
        if f"_{tag}_" in run:
            return tag
    return None


def _infer_arch(run: str) -> str:
    if "convnext_tiny" in run:
        return "convnext_tiny_2p5d5"
    if "swin_t" in run:
        return "swin_t_2p5d5"
    if "resnet50_2p5d" in run:
        return "resnet50_2p5d"
    return "other"


def _infer_seed(run: str) -> Optional[int]:
    match = re.search(r"_s(\d+)_", run)
    return int(match.group(1)) if match else None


def _load_metrics(mpath: Path) -> Dict[str, object]:
    return json.loads(mpath.read_text())


def _build_rows(outputs: Path) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for mpath in outputs.rglob("metrics.json"):
        run = mpath.parent.name
        if run.startswith("cv_"):
            continue
        dataset = _infer_dataset(run)
        if dataset is None:
            continue
        metrics = _load_metrics(mpath)
        val = metrics.get("val", {}) or {}
        test = metrics.get("test", {}) or {}
        patient = metrics.get("patient_level", {}).get("test", {}).get("max", {}) or {}
        patient_val = metrics.get("patient_level", {}).get("val", {}).get("max", {}) or {}
        rows.append(
            {
                "run": run,
                "dataset": dataset,
                "arch": _infer_arch(run),
                "seed": _infer_seed(run),
                "val_f2": patient_val.get("f2", val.get("f2")),
                "test_f2": test.get("f2"),
                "test_recall": test.get("recall"),
                "test_pr_auc": test.get("pr_auc"),
                "test_roc_auc": test.get("roc_auc"),
                "test_specificity": test.get("specificity"),
                "patient_test_f2_max": patient.get("f2"),
            }
        )
    return pd.DataFrame(rows)


def _select_best(df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    if df.empty:
        return df
    scored = df.copy()
    scored["score"] = scored["val_f2"].fillna(scored["test_f2"])
    scored = scored.sort_values("score", ascending=False)
    return scored.groupby(group_cols, as_index=False).head(1).drop(columns=["score"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Arch-upgrade summary for RAW/PPC/ICH runs")
    parser.add_argument("--outputs", type=str, default="outputs")
    parser.add_argument("--out_dir", type=str, default=None)
    args = parser.parse_args()

    outputs = Path(args.outputs)
    out_dir = Path(args.out_dir) if args.out_dir else outputs
    out_dir.mkdir(parents=True, exist_ok=True)

    df = _build_rows(outputs)

    best_overall = _select_best(df, ["dataset"])
    best_by_arch = _select_best(df, ["dataset", "arch"])
    summary = (
        df.groupby(["dataset", "arch"])
        .agg(
            test_f2_mean=("test_f2", "mean"),
            test_f2_std=("test_f2", "std"),
            test_recall_mean=("test_recall", "mean"),
            test_pr_auc_mean=("test_pr_auc", "mean"),
            test_roc_auc_mean=("test_roc_auc", "mean"),
        )
        .reset_index()
    )

    best_overall.to_csv(out_dir / "arch_upgrade_best_overall.csv", index=False)
    best_by_arch.to_csv(out_dir / "arch_upgrade_best_by_arch.csv", index=False)
    summary.to_csv(out_dir / "arch_upgrade_mean_std.csv", index=False)

    lines = [
        "# Arch Upgrade Summary",
        "",
        "## Best Overall (per dataset)",
        _md_table(best_overall),
        "",
        "## Best by Architecture (per dataset)",
        _md_table(best_by_arch),
        "",
        "## Mean/Std by Architecture",
        _md_table(summary),
        "",
    ]
    (out_dir / "arch_upgrade_report.md").write_text("\n".join(lines))
    print(f"Wrote arch_upgrade_best_overall.csv, arch_upgrade_best_by_arch.csv, arch_upgrade_mean_std.csv, arch_upgrade_report.md to {out_dir}")


if __name__ == "__main__":
    main()
