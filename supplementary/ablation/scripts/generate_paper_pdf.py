from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd


def _load_json(path: Path) -> Dict:
    return json.loads(path.read_text())


def _metric_with_ci(metrics: Dict, ci: Dict, key: str, decimals: int) -> str:
    val = metrics.get(key)
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return "NA"
    lo, hi = ci.get(key, (None, None))
    if lo is None or hi is None or pd.isna(lo) or pd.isna(hi):
        return f"{val:.{decimals}f}"
    return f"{val:.{decimals}f} [{lo:.{decimals}f}, {hi:.{decimals}f}]"


def _build_dataset_tables(
    slice_stats: Dict[str, Tuple[Path, str]],
    patient_stats: Dict[str, Tuple[Path, str]],
    decimals: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    slice_rows = []
    patient_rows = []
    for dataset, (spath, role) in slice_stats.items():
        obj = _load_json(spath)
        model = obj["model_a"] if role == "a" else obj["model_b"]
        m = model["metrics"]
        ci = model.get("ci", {})
        slice_rows.append(
            {
                "dataset": dataset.upper(),
                "F2 (95% CI)": _metric_with_ci(m, ci, "f2", decimals),
                "Recall (95% CI)": _metric_with_ci(m, ci, "recall", decimals),
                "PR-AUC (95% CI)": _metric_with_ci(m, ci, "pr_auc", decimals),
                "ROC-AUC (95% CI)": _metric_with_ci(m, ci, "roc_auc", decimals),
                "Specificity (95% CI)": _metric_with_ci(m, ci, "specificity", decimals),
            }
        )

    for dataset, (ppath, role) in patient_stats.items():
        obj = _load_json(ppath)
        model = obj["model_a"] if role == "a" else obj["model_b"]
        m = model["metrics"]
        ci = model.get("ci", {})
        patient_rows.append(
            {
                "dataset": dataset.upper(),
                "F2 (95% CI)": _metric_with_ci(m, ci, "f2", decimals),
                "Recall (95% CI)": _metric_with_ci(m, ci, "recall", decimals),
                "PR-AUC (95% CI)": _metric_with_ci(m, ci, "pr_auc", decimals),
                "ROC-AUC (95% CI)": _metric_with_ci(m, ci, "roc_auc", decimals),
                "Specificity (95% CI)": _metric_with_ci(m, ci, "specificity", decimals),
            }
        )

    return pd.DataFrame(slice_rows), pd.DataFrame(patient_rows)


def _build_pvalues_table(stats_dir: Path, decimals: int) -> pd.DataFrame:
    pairs = {
        "RAW vs PPC": stats_dir / "stat_tests_raw_vs_ppc_slice.json",
        "RAW vs ICH": stats_dir / "stat_tests_raw_vs_ich_slice.json",
        "PPC vs ICH": stats_dir / "stat_tests_ppc_vs_ich_slice.json",
    }
    rows = []
    for name, path in pairs.items():
        if not path.exists():
            continue
        obj = _load_json(path)
        rows.append(
            {
                "pair": name,
                "ROC-AUC p": obj.get("delong_roc_auc", {}).get("p", None),
                "PR-AUC p": obj.get("wilcoxon_pr_auc", {}).get("p", None),
                "McNemar Sens p": obj.get("mcnemar_sensitivity_p", None),
                "McNemar Spec p": obj.get("mcnemar_specificity_p", None),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        for col in df.columns[1:]:
            df[col] = df[col].map(lambda x: f"{x:.{decimals}f}" if x is not None and not pd.isna(x) else "NA")
    return df


def _save_pdf(tables: Dict[str, pd.DataFrame], out_pdf: Path) -> None:
    # Use matplotlib with non-interactive backend to avoid display issues.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    with PdfPages(out_pdf) as pdf:
        for title, df in tables.items():
            fig, ax = plt.subplots(figsize=(11, max(2, 0.35 * len(df) + 1.5)))
            ax.axis("off")
            ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
            table = ax.table(
                cellText=df.values,
                colLabels=df.columns,
                cellLoc="center",
                loc="center",
            )
            table.auto_set_font_size(False)
            table.set_fontsize(8)
            table.scale(1, 1.2)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper-ready tables (PDF + CSV) with CI and p-values.")
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--decimals", type=int, default=3)
    args = parser.parse_args()

    stats_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir) if args.out_dir else stats_dir / "paper_tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    slice_stats = {
        "raw": (stats_dir / "stat_tests_raw_vs_ppc_slice.json", "a"),
        "ppc": (stats_dir / "stat_tests_raw_vs_ppc_slice.json", "b"),
        "ich": (stats_dir / "stat_tests_raw_vs_ich_slice.json", "b"),
    }
    patient_stats = {
        "raw": (stats_dir / "stat_tests_raw_vs_ppc_patient.json", "a"),
        "ppc": (stats_dir / "stat_tests_raw_vs_ppc_patient.json", "b"),
        "ich": (stats_dir / "stat_tests_raw_vs_ich_patient.json", "b"),
    }

    slice_df, patient_df = _build_dataset_tables(slice_stats, patient_stats, args.decimals)
    pval_df = _build_pvalues_table(stats_dir, args.decimals)

    slice_df.to_csv(out_dir / "paper_table_slice_metrics_ci.csv", index=False)
    patient_df.to_csv(out_dir / "paper_table_patient_metrics_ci.csv", index=False)
    pval_df.to_csv(out_dir / "paper_table_pvalues.csv", index=False)

    tables = {
        "Slice-level metrics (95% CI)": slice_df,
        "Patient-level metrics (95% CI)": patient_df,
        "Pairwise p-values (slice-level tests)": pval_df,
    }
    out_pdf = out_dir / "paper_tables.pdf"
    _save_pdf(tables, out_pdf)

    print(f"Wrote PDF and CSV tables to {out_dir}")


if __name__ == "__main__":
    main()
