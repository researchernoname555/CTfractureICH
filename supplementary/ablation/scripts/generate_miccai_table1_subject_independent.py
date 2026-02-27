from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import pandas as pd


DATASET_ORDER = [
    "Windowing-Overall",
    "Windowing-Skull",
    "Brain-Bone-ICH",
]

DATASET_TO_PAPER = {
    "Windowing-Overall": "Overall Windowed CT",
    "Windowing-Skull": "Skull Windowed CT",
    "Brain-Bone-ICH": "Brain-Skull-ICH",
}

MODEL_ORDER_2P5D = ["ResNet-50", "VGG-16", "ConvNeXt-Tiny"]

OUT_COLUMNS = [
    "Dataset",
    "Input CT",
    "Model",
    "Accuracy",
    "Precision",
    "Sensitivity",
    "Specificity",
    "F2",
]


def _fmt(v: object, decimals: int) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "-"
    if isinstance(v, (int, float)):
        q = Decimal("1").scaleb(-decimals)  # e.g. decimals=4 -> 0.0001
        return str(Decimal(str(float(v))).quantize(q, rounding=ROUND_HALF_UP))
    return str(v)


def _load_2p5d(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"Dataset", "Model", "Accuracy", "Precision", "Recall", "Specificity", "F2"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"2.5D table missing columns: {sorted(missing)}")
    return df


def _load_1d(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"Dataset", "models", "Accuracy", "Precision", "Recall", "Specificity", "F2"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"1D table missing columns: {sorted(missing)}")
    return df


def _build_table(df_2p5d: pd.DataFrame, df_1d: pd.DataFrame, convnext_label_1d: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    for dataset in DATASET_ORDER:
        paper_dataset = DATASET_TO_PAPER.get(dataset, dataset)

        sub_2p5d = df_2p5d[df_2p5d["Dataset"] == dataset]
        if sub_2p5d.empty:
            raise ValueError(f"Missing 2.5D rows for dataset={dataset}")

        for model in MODEL_ORDER_2P5D:
            r = sub_2p5d[sub_2p5d["Model"] == model]
            if r.empty:
                raise ValueError(f"Missing 2.5D row for dataset={dataset}, model={model}")
            rr = r.iloc[0]
            rows.append(
                {
                    "Dataset": paper_dataset,
                    "Input CT": "3-slices (stacking)",
                    "Model": model,
                    "Accuracy": rr["Accuracy"],
                    "Precision": rr["Precision"],
                    "Sensitivity": rr["Recall"],
                    "Specificity": rr["Specificity"],
                    "F2": rr["F2"],
                }
            )

        sub_1d = df_1d[(df_1d["Dataset"] == dataset) & (df_1d["models"] == convnext_label_1d)]
        if sub_1d.empty:
            raise ValueError(f"Missing 1D ConvNeXt row for dataset={dataset} (models={convnext_label_1d})")
        rr = sub_1d.iloc[0]
        rows.append(
            {
                "Dataset": paper_dataset,
                "Input CT": "1-slice",
                "Model": "ConvNeXt-Tiny",
                "Accuracy": rr["Accuracy"],
                "Precision": rr["Precision"],
                "Sensitivity": rr["Recall"],
                "Specificity": rr["Specificity"],
                "F2": rr["F2"],
            }
        )

    return pd.DataFrame(rows, columns=OUT_COLUMNS)


def _to_markdown(df: pd.DataFrame, decimals: int) -> str:
    headers = OUT_COLUMNS
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        vals = []
        for col in headers:
            if col in {"Dataset", "Input CT", "Model"}:
                vals.append(str(row[col]))
            else:
                vals.append(_fmt(row[col], decimals))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def _to_latex(df: pd.DataFrame, decimals: int, caption: str, label: str) -> str:
    # Multirow format similar to the MICCAI PDF Table 1 (booktabs version).
    lines = [
        "% Requires: \\usepackage{booktabs} and \\usepackage{multirow}",
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\begin{tabular}{lllccccc}",
        "\\toprule",
        "Dataset & Input CT & Model & Accuracy & Precision & Sensitivity & Specificity & F2 \\\\",
        "\\midrule",
    ]

    def fmt_row(r: pd.Series) -> list[str]:
        return [
            _fmt(r["Accuracy"], decimals),
            _fmt(r["Precision"], decimals),
            _fmt(r["Sensitivity"], decimals),
            _fmt(r["Specificity"], decimals),
            _fmt(r["F2"], decimals),
        ]

    datasets = list(df["Dataset"].unique())
    for di, dataset in enumerate(datasets):
        sub = df[df["Dataset"] == dataset].reset_index(drop=True)
        if len(sub) != 4:
            # Expected 3x(3-slices) + 1x(1-slice)
            raise ValueError(f"Expected 4 rows per dataset for LaTeX formatting, got {len(sub)} for {dataset}")

        # First three rows share "3-slices (stacking)"
        first = sub.iloc[0]
        m = fmt_row(first)
        lines.append(
            f"\\multirow{{4}}{{*}}{{{dataset}}} & \\multirow{{3}}{{*}}{{3-slices (stacking)}} & {first['Model']} & {m[0]} & {m[1]} & {m[2]} & {m[3]} & {m[4]} \\\\"
        )

        for idx in [1, 2]:
            row = sub.iloc[idx]
            m = fmt_row(row)
            lines.append(
                f" &  & {row['Model']} & {m[0]} & {m[1]} & {m[2]} & {m[3]} & {m[4]} \\\\"
            )

        # Last row: 1-slice ConvNeXt-Tiny
        row = sub.iloc[3]
        m = fmt_row(row)
        lines.append(
            f" & 1-slice & {row['Model']} & {m[0]} & {m[1]} & {m[2]} & {m[3]} & {m[4]} \\\\"
        )

        if di != len(datasets) - 1:
            lines.append("\\midrule")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines)


def _dataset_multirow_cell(dataset: str) -> str:
    # Match the style used in the provided MICCAI LaTeX snippet (manual line breaks).
    if dataset == "Overall Windowed CT":
        top, bottom = "Overall", "Windowed CT"
    elif dataset == "Skull Windowed CT":
        top, bottom = "Skull", "Windowed CT"
    elif dataset == "Brain-Skull-ICH":
        top, bottom = "Brain-Skull", "-ICH"
    else:
        # Fallback: single-line.
        return f"\\small{{{dataset}}}"
    return "\\begin{tabular}[c]{@{}c@{}}\\small{" + top + "} \\\\ \\small{" + bottom + "} \\end{tabular}"


def _to_latex_miccai_snippet(df: pd.DataFrame, decimals: int, caption: str, label: str) -> str:
    # Match the exact LaTeX style the user provided (hline/cline + resizebox).
    lines = [
        "% Requires: \\usepackage{multirow}",
        "\\begin{table}[h]",
        f"\\caption{{{caption}}}",
        "\\centering",
        "\\resizebox{\\columnwidth}{!}{",
        "\\renewcommand{\\arraystretch}{1.25}%",
        "\\begin{tabular}{cccccccc}",
        "\\hline",
        "\\small{Dataset} &   \\small{Input CT} & \\small{Model} & \\small{Accuracy}  & \\small{Precision}    & \\small{Sensitivity} & \\small{Specificity} & \\small{F2}     \\\\ \\hline",
    ]

    datasets = list(df["Dataset"].unique())
    for dataset in datasets:
        sub = df[df["Dataset"] == dataset].reset_index(drop=True)
        if len(sub) != 4:
            raise ValueError(
                f"Expected 4 rows per dataset for MICCAI-snippet formatting, got {len(sub)} for {dataset}"
            )

        ds_cell = _dataset_multirow_cell(dataset)
        input_cell = "\\begin{tabular}[c]{@{}c@{}}\\small{3-slices} \\\\ \\small{(stacking)} \\end{tabular}"

        def metrics(row: pd.Series) -> list[str]:
            return [
                _fmt(row["Accuracy"], decimals),
                _fmt(row["Precision"], decimals),
                _fmt(row["Sensitivity"], decimals),
                _fmt(row["Specificity"], decimals),
                _fmt(row["F2"], decimals),
            ]

        # 3-slices rows (3 models)
        r0 = sub.iloc[0]
        m = metrics(r0)
        lines.append(
            f"\\multirow{{4}}{{*}}{{{ds_cell}}}  &   \\multirow{{3}}{{*}}{{{input_cell}}} "
            f"& \\small{{{r0['Model']}}}     & {m[0]}      & {m[1]}      & {m[2]}    & {m[3]}    & {m[4]} \\\\ \\cline{{3-8}} "
        )
        for idx in [1, 2]:
            r = sub.iloc[idx]
            m = metrics(r)
            cline = "\\cline{3-8}" if idx == 1 else "\\cline{2-8}"
            lines.append(f"& & \\small{{{r['Model']}}}        & {m[0]}      & {m[1]}      & {m[2]}    & {m[3]}    & {m[4]} \\\\ {cline} ")

        # 1-slice row (ConvNeXt-Tiny)
        r = sub.iloc[3]
        m = metrics(r)
        lines.append(
            f"& 1-slice & \\small{{{r['Model']}}} & {m[0]}      & {m[1]}      & {m[2]}    & {m[3]}    & {m[4]} \\\\ \\hline"
        )

    lines.extend(
        [
            "\\end{tabular}",
            "%",
            "}",
            f"\\label{{{label}}}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate MICCAI-style Table 1 (subject-independent slice-level fracture classification)."
    )
    parser.add_argument(
        "--table_2p5d",
        type=str,
        required=True,
        help="Path to 2.5D table CSV (newdataset_table.csv).",
    )
    parser.add_argument(
        "--table_1d",
        type=str,
        required=True,
        help="Path to 1D table CSV (table1_screenshot_format_1d.csv).",
    )
    parser.add_argument(
        "--convnext_label_1d",
        type=str,
        default="model-3",
        help="Value in 1D table's 'models' column that corresponds to ConvNeXt-Tiny.",
    )
    parser.add_argument(
        "--out_prefix",
        type=str,
        default="paper_tables/table1_subject_independent_rgbfix",
        help="Output prefix (without extension). Writes .csv/.md/.tex",
    )
    parser.add_argument("--decimals", type=int, default=4)
    parser.add_argument(
        "--caption",
        type=str,
        default="Subject-independent slice-level fracture classification performance.",
    )
    parser.add_argument("--label", type=str, default="table:results_independenceRaw")
    parser.add_argument(
        "--latex_style",
        type=str,
        choices=["booktabs", "miccai"],
        default="booktabs",
        help="LaTeX output style: 'booktabs' (clean) or 'miccai' (match the provided template snippet).",
    )
    args = parser.parse_args()

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    df_2p5d = _load_2p5d(Path(args.table_2p5d))
    df_1d = _load_1d(Path(args.table_1d))
    table = _build_table(df_2p5d, df_1d, convnext_label_1d=args.convnext_label_1d)

    csv_path = out_prefix.with_suffix(".csv")
    md_path = out_prefix.with_suffix(".md")
    tex_path = out_prefix.with_suffix(".tex")

    # Paper-ready CSV: keep metric columns formatted to a fixed number of decimals.
    table_csv = table.copy()
    for col in {"Accuracy", "Precision", "Sensitivity", "Specificity", "F2"}:
        table_csv[col] = table_csv[col].map(lambda x: _fmt(x, args.decimals))
    table_csv.to_csv(csv_path, index=False)
    md_path.write_text(_to_markdown(table, args.decimals))
    if args.latex_style == "miccai":
        tex = _to_latex_miccai_snippet(table, args.decimals, caption=args.caption, label=args.label)
    else:
        tex = _to_latex(table, args.decimals, caption=args.caption, label=args.label)
    tex_path.write_text(tex)

    print(f"Wrote {csv_path}, {md_path}, {tex_path}")


if __name__ == "__main__":
    main()
