from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _pick_run_from_table(table: pd.DataFrame, key: str) -> Optional[str]:
    if "name" not in table.columns or "run" not in table.columns:
        return None
    rows = table[table["name"].str.contains(key, case=False, na=False)]
    if rows.empty:
        return None
    return str(rows.iloc[0]["run"])


def _latest_dir(glob_path: Path) -> Optional[str]:
    items = sorted(glob_path.parent.glob(glob_path.name), key=lambda p: p.stat().st_mtime, reverse=True)
    return str(items[0].name) if items else None


def _markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(no rows)_"
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        rows.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join([header, sep] + rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate combined patient+slice summary + paper-ready report")
    parser.add_argument("--outputs", type=str, required=True, help="Path to outputs directory")
    args = parser.parse_args()

    out_dir = Path(args.outputs)
    out_dir.mkdir(parents=True, exist_ok=True)

    stat_patient = _read_json(out_dir / "stat_tests_patient.json")
    stat_slice = _read_json(out_dir / "stat_tests_slice.json")

    exp_table_path = out_dir / "experiment_table.csv"
    exp_table = pd.read_csv(exp_table_path) if exp_table_path.exists() else pd.DataFrame()

    miccai_path = out_dir / "miccai_summary.csv"
    miccai = pd.read_csv(miccai_path) if miccai_path.exists() else pd.DataFrame()

    cv_path = out_dir / "cv_two_stream_summary.csv"
    cv_summary = pd.read_csv(cv_path) if cv_path.exists() else pd.DataFrame()

    run_a = _pick_run_from_table(exp_table, "Two-stream best") or _latest_dir(out_dir / "two_stream_best_v2_s*")
    run_b = _pick_run_from_table(exp_table, "Baseline") or _latest_dir(out_dir / "benchmark_resnet50_2p5d_*")

    failure_dir = None
    failure_case_path = None
    for p in sorted((out_dir / "failure_cases").glob("*/failure_cases_test.csv")):
        failure_case_path = p
        failure_dir = p.parent
    fp_count = fn_count = None
    if failure_case_path and failure_case_path.exists():
        df_fc = pd.read_csv(failure_case_path)
        if "case" in df_fc.columns:
            counts = df_fc["case"].value_counts().to_dict()
            fp_count = int(counts.get("FP", 0))
            fn_count = int(counts.get("FN", 0))

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "run_a": run_a,
        "run_b": run_b,
        "patient_level": stat_patient,
        "slice_level": stat_slice,
        "cv_summary": miccai.to_dict(orient="records") if not miccai.empty else None,
        "failure_cases": {
            "path": str(failure_dir) if failure_dir else None,
            "fp_count": fp_count,
            "fn_count": fn_count,
        },
    }

    # Write combined JSON summary
    summary_json = out_dir / "final_summary.json"
    summary_json.write_text(json.dumps(summary, indent=2))

    # Build metrics summary table (patient + slice, model A/B)
    rows = []
    for level, stat in [("patient", stat_patient), ("slice", stat_slice)]:
        if not stat:
            continue
        thr = stat.get("threshold")
        for model_key in ["model_a", "model_b"]:
            m = stat.get(model_key, {}).get("metrics", {})
            if not m:
                continue
            rows.append(
                {
                    "level": level,
                    "model": model_key,
                    "threshold": thr,
                    "f2": m.get("f2"),
                    "recall": m.get("recall"),
                    "specificity": m.get("specificity"),
                    "precision": m.get("precision"),
                    "npv": m.get("npv"),
                    "roc_auc": m.get("roc_auc"),
                    "pr_auc": m.get("pr_auc"),
                    "balanced_accuracy": m.get("balanced_accuracy"),
                    "accuracy": m.get("accuracy"),
                    "brier": m.get("brier"),
                    "tp": m.get("tp"),
                    "fp": m.get("fp"),
                    "fn": m.get("fn"),
                    "tn": m.get("tn"),
                }
            )
    metrics_df = pd.DataFrame(rows)
    metrics_csv = out_dir / "metrics_summary.csv"
    metrics_md = out_dir / "metrics_summary.md"
    if not metrics_df.empty:
        metrics_df.to_csv(metrics_csv, index=False)
        metrics_md.write_text(_markdown_table(metrics_df))

    # Build report (paper-ready)
    report_lines = []
    report_lines.append("# MICCAI Summary Report")
    report_lines.append("")
    report_lines.append(f"Generated: {summary['generated_at']}")
    report_lines.append("")
    report_lines.append("## Runs")
    report_lines.append(f"- Model A (Two-stream best): `{run_a}`")
    report_lines.append(f"- Model B (Baseline ResNet50-2.5D): `{run_b}`")
    report_lines.append("")

    if stat_patient:
        report_lines.append("## Primary Comparison (Patient-level)")
        report_lines.append(f"Threshold (patient-level): {stat_patient.get('threshold')}")
        report_lines.append("")
        a = stat_patient.get("model_a", {}).get("metrics", {})
        b = stat_patient.get("model_b", {}).get("metrics", {})
        df = pd.DataFrame(
            [
                {"metric": "F2", "model_a": a.get("f2"), "model_b": b.get("f2")},
                {"metric": "Recall", "model_a": a.get("recall"), "model_b": b.get("recall")},
                {"metric": "Specificity", "model_a": a.get("specificity"), "model_b": b.get("specificity")},
                {"metric": "Accuracy", "model_a": a.get("accuracy"), "model_b": b.get("accuracy")},
            ]
        )
        report_lines.append(_markdown_table(df))
        report_lines.append("")
        report_lines.append("P-values")
        report_lines.append(
            f"- McNemar (sensitivity): {stat_patient.get('mcnemar_sensitivity_p')}\n"
            f"- McNemar (specificity): {stat_patient.get('mcnemar_specificity_p')}"
        )
        report_lines.append("")

    if stat_slice:
        report_lines.append("## Slice-level AUC (Defined)")
        report_lines.append(f"Threshold (slice-level): {stat_slice.get('threshold')}")
        report_lines.append("")
        a = stat_slice.get("model_a", {}).get("metrics", {})
        b = stat_slice.get("model_b", {}).get("metrics", {})
        df = pd.DataFrame(
            [
                {"metric": "ROC-AUC", "model_a": a.get("roc_auc"), "model_b": b.get("roc_auc")},
                {"metric": "PR-AUC", "model_a": a.get("pr_auc"), "model_b": b.get("pr_auc")},
            ]
        )
        report_lines.append(_markdown_table(df))
        report_lines.append("")
        report_lines.append("P-values")
        report_lines.append(
            f"- DeLong ROC-AUC p: {stat_slice.get('delong_roc_auc', {}).get('p')}\n"
            f"- Wilcoxon PR-AUC p: {stat_slice.get('wilcoxon_pr_auc', {}).get('p')}"
        )
        report_lines.append("")

    if not miccai.empty:
        report_lines.append("## Cross-Validation (5-fold, patient-level)")
        report_lines.append(_markdown_table(miccai))
        report_lines.append("")

    if not exp_table.empty:
        report_lines.append("## Ablation Summary (experiment_table)")
        report_lines.append(_markdown_table(exp_table))
        report_lines.append("")

    if failure_dir:
        report_lines.append("## Failure Case Analysis")
        report_lines.append(f"- Failure cases path: `{failure_dir}`")
        report_lines.append(f"- FP count: {fp_count}")
        report_lines.append(f"- FN count: {fn_count}")
        report_lines.append("")

    report_path = out_dir / "paper_report.md"
    report_path.write_text("\n".join(report_lines))

    print(f"Wrote {summary_json} and {report_path}")
    if metrics_df is not None and not metrics_df.empty:
        print(f"Wrote {metrics_csv} and {metrics_md}")


if __name__ == "__main__":
    main()
