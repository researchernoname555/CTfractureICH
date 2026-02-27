from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd


DATASET_ORDER = ["raw", "ppc", "ich"]
ARCH_ORDER = ["resnet50_2p5d", "convnext_tiny_2p5d5", "swin_t_2p5d5"]
ARCH_LABELS = {
    "resnet50_2p5d": "ResNet50-2.5D",
    "convnext_tiny_2p5d5": "ConvNeXt-Tiny-5slice",
    "swin_t_2p5d5": "Swin-T-5slice",
}


def _fmt(val: float | None, decimals: int) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    return f"{val:.{decimals}f}"


def _latex_table(headers: List[str], rows: List[List[str]], caption: str, label: str) -> str:
    cols = "l" + "c" * (len(headers) - 1)
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{cols}}}",
        "\\hline",
        " & ".join(headers) + " \\\\",
        "\\hline",
    ]
    for row in rows:
        lines.append(" & ".join(row) + " \\\\")
    lines += ["\\hline", "\\end{tabular}", "\\end{table}"]
    return "\n".join(lines)


def _make_best_by_arch(df: pd.DataFrame, decimals: int) -> pd.DataFrame:
    rows = []
    for dataset in DATASET_ORDER:
        sub = df[df["dataset"] == dataset]
        if sub.empty:
            continue
        best_f2 = sub["test_f2"].max()
        for arch in ARCH_ORDER:
            row = sub[sub["arch"] == arch]
            if row.empty:
                continue
            r = row.iloc[0].to_dict()
            f2 = r.get("test_f2")
            f2_str = _fmt(f2, decimals)
            if f2 == best_f2:
                f2_str = f"\\textbf{{{f2_str}}}"
            rows.append(
                {
                    "dataset": dataset.upper(),
                    "arch": ARCH_LABELS.get(arch, arch),
                    "test_f2": f2_str,
                    "test_recall": _fmt(r.get("test_recall"), decimals),
                    "test_pr_auc": _fmt(r.get("test_pr_auc"), decimals),
                    "test_roc_auc": _fmt(r.get("test_roc_auc"), decimals),
                    "test_specificity": _fmt(r.get("test_specificity"), decimals),
                }
            )
    return pd.DataFrame(rows)


def _make_mean_std(df: pd.DataFrame, decimals: int) -> pd.DataFrame:
    rows = []
    for dataset in DATASET_ORDER:
        sub = df[df["dataset"] == dataset]
        if sub.empty:
            continue
        for arch in ARCH_ORDER:
            row = sub[sub["arch"] == arch]
            if row.empty:
                continue
            r = row.iloc[0].to_dict()
            f2_mean = r.get("test_f2_mean")
            f2_std = r.get("test_f2_std")
            f2_str = f"{_fmt(f2_mean, decimals)} ± {_fmt(f2_std, decimals)}"
            rows.append(
                {
                    "dataset": dataset.upper(),
                    "arch": ARCH_LABELS.get(arch, arch),
                    "test_f2_mean_std": f2_str,
                    "test_recall_mean": _fmt(r.get("test_recall_mean"), decimals),
                    "test_pr_auc_mean": _fmt(r.get("test_pr_auc_mean"), decimals),
                    "test_roc_auc_mean": _fmt(r.get("test_roc_auc_mean"), decimals),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LaTeX paper tables from arch-upgrade summaries.")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory with arch_upgrade_*.csv files")
    parser.add_argument("--out_dir", type=str, default=None, help="Output directory for paper tables")
    parser.add_argument("--decimals", type=int, default=3)
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    out_dir = Path(args.out_dir) if args.out_dir else input_dir / "paper_tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    best_by_arch_path = input_dir / "arch_upgrade_best_by_arch.csv"
    mean_std_path = input_dir / "arch_upgrade_mean_std.csv"
    if not best_by_arch_path.exists():
        raise FileNotFoundError(best_by_arch_path)
    if not mean_std_path.exists():
        raise FileNotFoundError(mean_std_path)

    best_by_arch = pd.read_csv(best_by_arch_path)
    mean_std = pd.read_csv(mean_std_path)

    best_table = _make_best_by_arch(best_by_arch, args.decimals)
    mean_table = _make_mean_std(mean_std, args.decimals)

    best_csv = out_dir / "paper_table_best_by_arch.csv"
    mean_csv = out_dir / "paper_table_mean_std.csv"
    best_table.to_csv(best_csv, index=False)
    mean_table.to_csv(mean_csv, index=False)

    best_tex = _latex_table(
        ["Dataset", "Architecture", "F2", "Recall", "PR-AUC", "ROC-AUC", "Specificity"],
        best_table[["dataset", "arch", "test_f2", "test_recall", "test_pr_auc", "test_roc_auc", "test_specificity"]]
        .values.tolist(),
        "Best test metrics per dataset and architecture (bold = best F2 within dataset).",
        "tab:arch_upgrade_best",
    )
    (out_dir / "paper_table_best_by_arch.tex").write_text(best_tex)

    mean_tex = _latex_table(
        ["Dataset", "Architecture", "F2 (mean±std)", "Recall", "PR-AUC", "ROC-AUC"],
        mean_table[
            ["dataset", "arch", "test_f2_mean_std", "test_recall_mean", "test_pr_auc_mean", "test_roc_auc_mean"]
        ].values.tolist(),
        "Mean test metrics across seeds per dataset and architecture.",
        "tab:arch_upgrade_mean",
    )
    (out_dir / "paper_table_mean_std.tex").write_text(mean_tex)

    print(f"Wrote {best_csv}, {mean_csv}, paper_table_best_by_arch.tex, paper_table_mean_std.tex to {out_dir}")


if __name__ == "__main__":
    main()
