from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import yaml

from src.utils.metrics import compute_auc, compute_metrics


DATASET_LABELS = {
    "dataset_windowing_img_overall": "Windowing-Overall",
    "dataset_windowing_img_skull": "Windowing-Skull",
    "dataset_img_ich_brain_bone": "Brain-Bone-ICH",
}

MODEL_LABELS = {
    "resnet50": "ResNet-50",
    "vgg16": "VGG-16",
    "convnext_tiny": "ConvNeXt-Tiny",
    "swin_t": "Swin-T",
}

TABLE_COLUMNS = [
    "Dataset",
    "Model",
    "Accuracy",
    "Precision",
    "Recall",
    "Specificity",
    "F2",
    "PR-AUC",
    "ROC-AUC",
]


def _normalize_dataset_dir(value: object) -> str | None:
    if value is None:
        return None
    return Path(str(value)).name


def _is_newdataset_config(cfg: Dict[str, object]) -> bool:
    data = cfg.get("data", {})
    if not isinstance(data, dict):
        return False
    train_csv = str(data.get("train_csv", ""))
    dataset_dir = _normalize_dataset_dir(data.get("dataset_dir"))
    if dataset_dir not in DATASET_LABELS:
        return False
    return "train_split_rows.csv" in train_csv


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
        "PR-AUC": test.get("pr_auc"),
        "ROC-AUC": test.get("roc_auc"),
    }


def _load_preds_for_metrics(pred_path: Path) -> pd.DataFrame:
    df = pd.read_csv(pred_path)
    if "label" not in df and "Fracture_Yes_No" in df:
        df["label"] = df["Fracture_Yes_No"]
    if "prob" not in df and "logit" in df:
        df["prob"] = 1.0 / (1.0 + np.exp(-df["logit"].astype(float)))
    return df


def _compute_metrics_from_predictions(pred_path: Path, threshold: float) -> Dict[str, float | None]:
    df = _load_preds_for_metrics(pred_path)
    y = df["label"].values.astype(float)
    p = df["prob"].values.astype(float)
    metrics = compute_metrics(y, p, threshold)
    metrics.update(compute_auc(y, p))
    return {
        "Accuracy": metrics.get("accuracy"),
        "Precision": metrics.get("precision"),
        "Recall": metrics.get("recall"),
        "Specificity": metrics.get("specificity"),
        "F2": metrics.get("f2"),
        "PR-AUC": metrics.get("pr_auc"),
        "ROC-AUC": metrics.get("roc_auc"),
    }


def _parse_labels_from_name(name: str) -> Tuple[str | None, str | None]:
    dataset = None
    if "_overall_newds" in name:
        dataset = DATASET_LABELS["dataset_windowing_img_overall"]
    elif "_skull_newds" in name:
        dataset = DATASET_LABELS["dataset_windowing_img_skull"]
    elif "_ich_newds" in name:
        dataset = DATASET_LABELS["dataset_img_ich_brain_bone"]

    model = None
    if "resnet50" in name:
        model = MODEL_LABELS["resnet50"]
    elif "vgg16" in name:
        model = MODEL_LABELS["vgg16"]
    elif "convnext_tiny" in name:
        model = MODEL_LABELS["convnext_tiny"]
    elif "swin_t" in name:
        model = MODEL_LABELS["swin_t"]
    return dataset, model


def _collect_ensemble_runs(outputs: Path) -> Dict[Tuple[str, str], Dict[str, object]]:
    best: Dict[Tuple[str, str], Dict[str, object]] = {}
    for metrics_path in outputs.glob("ensemble_*/metrics.json"):
        run_dir = metrics_path.parent
        dataset, model = _parse_labels_from_name(run_dir.name)
        if dataset is None or model is None:
            continue
        metrics = json.loads(metrics_path.read_text())
        key = (dataset, model)
        score = _score_for_best(metrics)
        if key not in best or score > best[key]["score"]:
            best[key] = {
                "run": run_dir.name,
                "path": run_dir,
                "metrics": metrics,
                "score": score,
            }
    return best


def _collect_best_runs(outputs: Path, ensemble_only: bool = False) -> Dict[Tuple[str, str], Dict[str, object]]:
    best: Dict[Tuple[str, str], Dict[str, object]] = {}
    if not ensemble_only:
        for cfg_path in outputs.glob("*/config.yaml"):
            run_dir = cfg_path.parent
            metrics_path = run_dir / "metrics.json"
            if not metrics_path.exists():
                continue
            cfg = yaml.safe_load(cfg_path.read_text())
            if not _is_newdataset_config(cfg):
                continue
            dataset_dir = _normalize_dataset_dir(cfg.get("data", {}).get("dataset_dir"))
            model_arch = cfg.get("model", {}).get("arch")
            if dataset_dir not in DATASET_LABELS or model_arch not in MODEL_LABELS:
                continue
            metrics = json.loads(metrics_path.read_text())
            key = (DATASET_LABELS[dataset_dir], MODEL_LABELS[model_arch])
            score = _score_for_best(metrics)
            if key not in best or score > best[key]["score"]:
                best[key] = {
                    "run": run_dir.name,
                    "path": run_dir,
                    "metrics": metrics,
                    "score": score,
                }

    ensemble_best = _collect_ensemble_runs(outputs)
    for key, entry in ensemble_best.items():
        if key not in best or entry["score"] > best[key]["score"]:
            best[key] = entry
    return best


def _build_table(
    best: Dict[Tuple[str, str], Dict[str, object]],
    fixed_threshold: float | None = None,
) -> pd.DataFrame:
    rows = []
    dataset_order = [
        DATASET_LABELS["dataset_windowing_img_overall"],
        DATASET_LABELS["dataset_windowing_img_skull"],
        DATASET_LABELS["dataset_img_ich_brain_bone"],
    ]
    model_order = [
        MODEL_LABELS["resnet50"],
        MODEL_LABELS["vgg16"],
        MODEL_LABELS["convnext_tiny"],
        MODEL_LABELS["swin_t"],
    ]
    for dataset in dataset_order:
        for model in model_order:
            entry = best.get((dataset, model))
            if not entry:
                continue
            if fixed_threshold is not None:
                pred_path = Path(entry["path"]) / "predictions_test.csv"
                if pred_path.exists():
                    metrics = _compute_metrics_from_predictions(pred_path, fixed_threshold)
                else:
                    metrics = _extract_test_metrics(entry["metrics"])
            else:
                metrics = _extract_test_metrics(entry["metrics"])
            row = {"Dataset": dataset, "Model": model}
            row.update(metrics)
            rows.append(row)
    return pd.DataFrame(rows, columns=TABLE_COLUMNS)


def _format_value(value: object, decimals: int) -> str:
    if isinstance(value, (int, float)):
        return f"{value:.{decimals}f}"
    return ""


def _to_markdown(table: pd.DataFrame, decimals: int) -> str:
    headers = TABLE_COLUMNS
    rows = []
    for _, row in table.iterrows():
        rows.append([_format_value(row[col], decimals) if col not in {"Dataset", "Model"} else row[col] for col in headers])
    lines = []
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _to_latex(table: pd.DataFrame, decimals: int) -> str:
    headers = TABLE_COLUMNS
    rows = []
    for _, row in table.iterrows():
        rows.append([_format_value(row[col], decimals) if col not in {"Dataset", "Model"} else row[col] for col in headers])
    col_spec = "l l " + " ".join(["r"] * (len(headers) - 2))
    lines = []
    lines.append("\\begin{tabular}{" + col_spec + "}")
    lines.append("\\hline")
    lines.append(" & ".join(headers) + " \\\\")
    lines.append("\\hline")
    for row in rows:
        lines.append(" & ".join(row) + " \\\\")
    lines.append("\\hline")
    lines.append("\\end{tabular}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper-ready table for new dataset")
    parser.add_argument("--outputs", type=str, default="outputs")
    parser.add_argument("--out_dir", type=str, default="outputs")
    parser.add_argument("--decimals", type=int, default=4)
    parser.add_argument("--ensemble_only", action="store_true", help="Use only ensemble_* runs")
    parser.add_argument("--fixed_threshold", type=float, default=None, help="Use a fixed global threshold")
    args = parser.parse_args()

    outputs = Path(args.outputs)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best = _collect_best_runs(outputs, ensemble_only=bool(args.ensemble_only))
    table = _build_table(best, fixed_threshold=args.fixed_threshold)

    csv_path = out_dir / "newdataset_table.csv"
    md_path = out_dir / "newdataset_table.md"
    tex_path = out_dir / "newdataset_table.tex"

    table.to_csv(csv_path, index=False)

    if not table.empty:
        md_path.write_text(_to_markdown(table, args.decimals))
        tex_path.write_text(_to_latex(table, args.decimals))
    else:
        md_path.write_text("No runs found.")
        tex_path.write_text("% No runs found.")

    print(f"Wrote {csv_path}, {md_path}, {tex_path}")


if __name__ == "__main__":
    main()
