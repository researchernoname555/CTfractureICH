from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import pandas as pd


DATASETS = {
    "raw": "benchmark_resnet50_2p5d_raw_splitv2",
    "ppc": "benchmark_resnet50_2p5d_ppc_splitv2",
    "ich": "benchmark_resnet50_2p5d_ich_splitv2",
}


def _best_run(outputs: Path, prefix: str) -> Optional[Path]:
    best = None
    best_f2 = -1
    for run in outputs.glob(f"{prefix}_s*"):
        mpath = run / "metrics.json"
        if not mpath.exists():
            continue
        m = json.loads(mpath.read_text())
        f2 = m.get("patient_level", {}).get("val", {}).get("max", {}).get("f2")
        if f2 is None:
            f2 = m.get("val", {}).get("f2")
        if f2 is None:
            continue
        if f2 > best_f2:
            best_f2 = f2
            best = run
    return best


def _metric_row(run: Path, label: str) -> Dict[str, object]:
    m = json.loads((run / "metrics.json").read_text())
    test = m.get("test", {})
    patient = m.get("patient_level", {}).get("test", {}).get("max", {})
    return {
        "dataset": label,
        "run": run.name,
        "test_f2": test.get("f2"),
        "test_recall": test.get("recall"),
        "test_pr_auc": test.get("pr_auc"),
        "test_roc_auc": test.get("roc_auc"),
        "test_specificity": test.get("specificity"),
        "patient_test_f2_max": patient.get("f2"),
    }


def _read_stat(path: Path) -> Optional[Dict[str, object]]:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description="Dataset comparison report (RAW vs PPC vs ICH)")
    parser.add_argument("--outputs", type=str, default="outputs")
    parser.add_argument("--out_dir", type=str, default="outputs")
    args = parser.parse_args()

    outputs = Path(args.outputs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Best runs
    best_runs = {}
    rows = []
    for tag, prefix in DATASETS.items():
        run = _best_run(outputs, prefix)
        if run is None:
            continue
        best_runs[tag] = run
        rows.append(_metric_row(run, tag))

    summary_df = pd.DataFrame(rows)
    summary_csv = out_dir / "dataset_compare_summary.csv"
    summary_md = out_dir / "dataset_compare_report.md"
    if not summary_df.empty:
        summary_df.to_csv(summary_csv, index=False)

    # Pairwise stats
    stat_pairs = {
        "raw_vs_ppc": (
            outputs / "stat_tests_raw_vs_ppc_patient.json",
            outputs / "stat_tests_raw_vs_ppc_slice.json",
        ),
        "raw_vs_ich": (
            outputs / "stat_tests_raw_vs_ich_patient.json",
            outputs / "stat_tests_raw_vs_ich_slice.json",
        ),
        "ppc_vs_ich": (
            outputs / "stat_tests_ppc_vs_ich_patient.json",
            outputs / "stat_tests_ppc_vs_ich_slice.json",
        ),
    }

    pair_rows = []
    for name, (p_path, s_path) in stat_pairs.items():
        p = _read_stat(p_path)
        s = _read_stat(s_path)
        if p is None and s is None:
            continue
        pair_rows.append(
            {
                "pair": name,
                "patient_f2_model_a": p.get("model_a", {}).get("metrics", {}).get("f2") if p else None,
                "patient_f2_model_b": p.get("model_b", {}).get("metrics", {}).get("f2") if p else None,
                "patient_mcnemar_sens_p": p.get("mcnemar_sensitivity_p") if p else None,
                "slice_roc_auc_p": s.get("delong_roc_auc", {}).get("p") if s else None,
                "slice_pr_auc_p": s.get("wilcoxon_pr_auc", {}).get("p") if s else None,
            }
        )
    pair_df = pd.DataFrame(pair_rows)

    # CV summaries
    cv_rows = []
    for tag in DATASETS.keys():
        cv_path = outputs / f"cv_{tag}_summary.csv"
        if not cv_path.exists():
            continue
        cv_df = pd.read_csv(cv_path)
        for metric in ["val_f2", "val_recall", "val_pr_auc", "val_roc_auc"]:
            row = cv_df[cv_df["metric"] == metric]
            if row.empty:
                continue
            cv_rows.append(
                {
                    "dataset": tag,
                    "metric": metric,
                    "mean": float(row["mean"].values[0]),
                    "std": float(row["std"].values[0]),
                }
            )
    cv_df = pd.DataFrame(cv_rows)

    # Write report
    lines = []
    lines.append("# Dataset Comparison Report")
    lines.append("")
    lines.append("## Best Runs (per dataset)")
    if not summary_df.empty:
        lines.append(summary_df.to_markdown(index=False))
    else:
        lines.append("_(No runs found)_")
    lines.append("")

    lines.append("## Pairwise Statistical Tests")
    if not pair_df.empty:
        lines.append(pair_df.to_markdown(index=False))
    else:
        lines.append("_(No stat test files found)_")
    lines.append("")

    lines.append("## CV Summary (val metrics)")
    if not cv_df.empty:
        lines.append(cv_df.to_markdown(index=False))
    else:
        lines.append("_(No CV summaries found)_")
    lines.append("")

    summary_md.write_text("\n".join(lines))
    print(f"Wrote {summary_csv} and {summary_md}")


if __name__ == "__main__":
    main()
