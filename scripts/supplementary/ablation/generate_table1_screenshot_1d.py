from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import yaml


DATASET_LABELS = {
    "dataset_windowing_img_overall": "Windowing-Overall",
    "dataset_windowing_img_skull": "Windowing-Skull",
    "dataset_img_ich_brain_bone": "Brain-Bone-ICH",
}

DATASET_ORDER = [
    "Windowing-Overall",
    "Windowing-Skull",
    "Brain-Bone-ICH",
]

BASE_MODEL_LABELS = {
    "resnet50": "ResNet-50",
    "vgg16": "VGG-16",
    "convnext_tiny": "ConvNeXt-Tiny",
}

MODEL_ORDER = ["resnet50", "vgg16", "convnext_tiny"]

TABLE_COLUMNS = ["Dataset", "models", "Accuracy", "Precision", "Recall", "Specificity", "F2"]


def _normalize_dataset_dir(value: object) -> str | None:
    if value is None:
        return None
    return Path(str(value)).name


def _is_1d_config(cfg: Dict[str, object]) -> bool:
    data = cfg.get("data", {})
    model = cfg.get("model", {})
    if not isinstance(data, dict) or not isinstance(model, dict):
        return False
    # 1D experiments can be either grayscale (in_channels=1) or true RGB (in_channels=3),
    # e.g. HU-to-RGB inputs for Brain-Bone-ICH.
    in_channels = int(model.get("in_channels", 1))
    return (not bool(data.get("two_point_five_d", False))) and in_channels in {1, 3}


def _score_for_best(metrics: Dict[str, object]) -> float:
    val = metrics.get("val", {}) if isinstance(metrics.get("val"), dict) else {}
    test = metrics.get("test", {}) if isinstance(metrics.get("test"), dict) else {}
    return float(val.get("f2", test.get("f2", -1.0)))


def _extract_test_metrics(metrics: Dict[str, object]) -> Dict[str, float | None]:
    test = metrics.get("test", {}) if isinstance(metrics.get("test"), dict) else {}
    return {
        "Accuracy": test.get("accuracy"),
        "Precision": test.get("precision"),
        "Recall": test.get("recall"),
        "Specificity": test.get("specificity"),
        "F2": test.get("f2"),
    }


def _collect_best_runs(outputs: Path, only_1d: bool = True) -> Dict[Tuple[str, str], Dict[str, object]]:
    best: Dict[Tuple[str, str], Dict[str, object]] = {}
    for cfg_path in outputs.glob("*/config.yaml"):
        run_dir = cfg_path.parent
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.exists():
            continue

        cfg = yaml.safe_load(cfg_path.read_text())
        data_cfg = cfg.get("data", {}) if isinstance(cfg, dict) else {}
        model_cfg = cfg.get("model", {}) if isinstance(cfg, dict) else {}

        if not isinstance(data_cfg, dict) or not isinstance(model_cfg, dict):
            continue

        dataset_dir = _normalize_dataset_dir(data_cfg.get("dataset_dir"))
        arch = str(model_cfg.get("arch", ""))

        if dataset_dir not in DATASET_LABELS:
            continue
        if arch not in MODEL_ORDER:
            continue
        if only_1d and not _is_1d_config(cfg):
            continue

        metrics = json.loads(metrics_path.read_text())
        key = (DATASET_LABELS[dataset_dir], arch)
        score = _score_for_best(metrics)

        if key not in best or score > best[key]["score"]:
            best[key] = {
                "run": run_dir.name,
                "path": run_dir,
                "score": score,
                "metrics": metrics,
            }

    return best


def _build_table(best: Dict[Tuple[str, str], Dict[str, object]], model_labels: Dict[str, str]) -> pd.DataFrame:
    rows = []
    for dataset in DATASET_ORDER:
        for arch in MODEL_ORDER:
            entry = best.get((dataset, arch))
            if not entry:
                continue
            metrics = _extract_test_metrics(entry["metrics"])
            row = {
                "Dataset": dataset,
                "models": model_labels[arch],
                **metrics,
            }
            rows.append(row)
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def _format_value(value: object, decimals: int) -> str:
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        return f"{float(value):.{decimals}f}"
    return str(value)


def _to_markdown(table: pd.DataFrame, decimals: int) -> str:
    lines = [
        "| " + " | ".join(TABLE_COLUMNS) + " |",
        "| " + " | ".join(["---"] * len(TABLE_COLUMNS)) + " |",
    ]
    for _, row in table.iterrows():
        vals = [_format_value(row[col], decimals) if col not in {"Dataset", "models"} else str(row[col]) for col in TABLE_COLUMNS]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _to_latex(table: pd.DataFrame, decimals: int) -> str:
    lines = [
        "% Requires: \\usepackage{booktabs} and \\usepackage{multirow}",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Slice-level classification performance across windowing variants (1D inputs, model-3 = conv_tiny).}",
        "\\begin{tabular}{llccccc}",
        "\\toprule",
        "Dataset & models & Accuracy & Precision & Recall & Specificity & F2 \\\\",
        "\\midrule",
    ]

    available_datasets = [dataset for dataset in DATASET_ORDER if not table[table["Dataset"] == dataset].empty]
    for i, dataset in enumerate(available_datasets):
        subset = table[table["Dataset"] == dataset]
        rows = subset.to_dict("records")
        first = rows[0]
        first_vals = [
            dataset,
            str(first["models"]),
            _format_value(first["Accuracy"], decimals),
            _format_value(first["Precision"], decimals),
            _format_value(first["Recall"], decimals),
            _format_value(first["Specificity"], decimals),
            _format_value(first["F2"], decimals),
        ]
        lines.append(
            f"\\multirow{{{len(rows)}}}{{*}}{{{first_vals[0]}}} & {first_vals[1]} & {first_vals[2]} & {first_vals[3]} & {first_vals[4]} & {first_vals[5]} & {first_vals[6]} \\\\" 
        )

        for row in rows[1:]:
            vals = [
                str(row["models"]),
                _format_value(row["Accuracy"], decimals),
                _format_value(row["Precision"], decimals),
                _format_value(row["Recall"], decimals),
                _format_value(row["Specificity"], decimals),
                _format_value(row["F2"], decimals),
            ]
            lines.append(f" & {vals[0]} & {vals[1]} & {vals[2]} & {vals[3]} & {vals[4]} & {vals[5]} \\\\" )

        if i != len(available_datasets) - 1:
            lines.append("\\midrule")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate screenshot-style Table 1 using 1D runs")
    parser.add_argument("--outputs", type=str, default="outputs")
    parser.add_argument("--out_prefix", type=str, default="paper_tables/table1_screenshot_format_1d")
    parser.add_argument("--decimals", type=int, default=4)
    parser.add_argument("--model3_label", type=str, default="model-3")
    parser.add_argument("--model3_arch", type=str, default="convnext_tiny")
    parser.add_argument("--allow_non1d", action="store_true")
    args = parser.parse_args()

    outputs = Path(args.outputs)
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    model_labels = dict(BASE_MODEL_LABELS)
    if args.model3_arch in model_labels:
        model_labels[args.model3_arch] = args.model3_label

    best = _collect_best_runs(outputs, only_1d=not bool(args.allow_non1d))
    table = _build_table(best, model_labels=model_labels)

    csv_path = out_prefix.with_suffix(".csv")
    md_path = out_prefix.with_suffix(".md")
    tex_path = out_prefix.with_suffix(".tex")
    runs_path = out_prefix.parent / f"{out_prefix.name}_runs_used.csv"

    table.to_csv(csv_path, index=False)

    if table.empty:
        md_path.write_text("No matching runs found.\n")
        tex_path.write_text("% No matching runs found.\n")
        pd.DataFrame(columns=["Dataset", "arch", "run", "path", "score"]).to_csv(runs_path, index=False)
    else:
        md_path.write_text(_to_markdown(table, args.decimals) + "\n")
        tex_path.write_text(_to_latex(table, args.decimals) + "\n")
        used_rows = []
        for dataset in DATASET_ORDER:
            for arch in MODEL_ORDER:
                key = (dataset, arch)
                entry = best.get(key)
                if not entry:
                    continue
                used_rows.append(
                    {
                        "Dataset": dataset,
                        "arch": arch,
                        "run": entry["run"],
                        "path": str(entry["path"]),
                        "score": entry["score"],
                    }
                )
        pd.DataFrame(used_rows).to_csv(runs_path, index=False)

    print(f"Wrote {csv_path}, {md_path}, {tex_path}, {runs_path}")


if __name__ == "__main__":
    main()
