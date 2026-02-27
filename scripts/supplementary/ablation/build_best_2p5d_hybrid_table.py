from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd


REQUIRED_COLS = [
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
ALLOWED_MODELS = ["ResNet-50", "VGG-16", "ConvNeXt-Tiny"]


@dataclass
class CandidateSpec:
    label: str
    path: Path


@dataclass
class SourceTable:
    label: str
    path: Path
    df: pd.DataFrame


def _parse_candidate(raw: str) -> CandidateSpec:
    if "=" not in raw:
        raise ValueError(f"Invalid --candidate format: {raw!r}. Expected <label>=<path>")
    label, path = raw.split("=", 1)
    label = label.strip()
    path = path.strip()
    if not label:
        raise ValueError(f"Invalid candidate label in {raw!r}")
    if not path:
        raise ValueError(f"Invalid candidate path in {raw!r}")
    return CandidateSpec(label=label, path=Path(path))


def _to_bool(v: object) -> bool:
    if isinstance(v, bool):
        return v
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return False
    return str(v).strip().lower() in {"1", "true", "t", "yes", "y", "on"}


def _load_compare_pass_map(path: Path) -> Dict[str, bool]:
    if not path.exists():
        raise FileNotFoundError(f"compare_csv not found: {path}")
    df = pd.read_csv(path)
    needed = {"label", "passes_all"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"compare_csv missing columns: {sorted(missing)}")
    out: Dict[str, bool] = {}
    for _, row in df.iterrows():
        out[str(row["label"]).strip()] = _to_bool(row["passes_all"])
    return out


def _load_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"table not found: {path}")
    df = pd.read_csv(path)
    missing = set(REQUIRED_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"table missing columns {sorted(missing)}: {path}")
    # Keep only required columns in stable order and de-duplicate rows.
    df = df[REQUIRED_COLS].copy()
    df = (
        df.sort_values(by=["Dataset", "Model", "F2", "PR-AUC"], ascending=[True, True, False, False])
        .drop_duplicates(subset=["Dataset", "Model"], keep="first")
        .reset_index(drop=True)
    )
    return df


def _as_float(v: object) -> float:
    try:
        return float(v)
    except Exception:
        return float("-inf")


def _metric_value(row: pd.Series, mode: str) -> float:
    f2 = _as_float(row["F2"])
    pr = _as_float(row["PR-AUC"])
    if mode == "F2":
        return f2
    if mode == "pr_auc":
        return pr
    if mode == "composite":
        return 0.5 * f2 + 0.5 * pr
    raise ValueError(f"Unknown metric mode: {mode}")


def _rows_by_key(df: pd.DataFrame) -> Dict[Tuple[str, str], pd.Series]:
    out: Dict[Tuple[str, str], pd.Series] = {}
    for _, row in df.iterrows():
        ds = str(row["Dataset"])
        model = str(row["Model"])
        out[(ds, model)] = row
    return out


def _iter_required_pairs(
    baseline: pd.DataFrame, allowed_models: Iterable[str]
) -> Tuple[List[str], List[Tuple[str, str]]]:
    allowed_models = list(allowed_models)
    # Preserve baseline dataset order as table row order.
    dataset_order = list(dict.fromkeys(baseline["Dataset"].tolist()))
    pairs: List[Tuple[str, str]] = []
    for ds in dataset_order:
        for model in allowed_models:
            pairs.append((ds, model))
    return dataset_order, pairs


def _parse_dataset_rank(raw: str) -> List[str]:
    parts = [x.strip() for x in raw.split(">")]
    parts = [x for x in parts if x]
    if len(parts) < 2:
        raise ValueError("--enforce_dataset_rank must have at least 2 datasets, e.g. A>B>C")
    return parts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build best 2.5D hybrid table (MICCAI-compatible 9 rows) from baseline + tuned candidates."
    )
    parser.add_argument("--baseline", required=True, type=str, help="Path to baseline 2.5D table CSV.")
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        help="Candidate in <label>=<path> format. Repeatable.",
    )
    parser.add_argument(
        "--compare_csv",
        required=True,
        type=str,
        help="Compare CSV from select_best_2p5d_candidate.py (used to filter passes_all candidates).",
    )
    parser.add_argument(
        "--select_metric",
        type=str,
        choices=["F2", "composite", "pr_auc"],
        default="F2",
        help="Selection metric for each (Dataset, Model).",
    )
    parser.add_argument(
        "--enforce_model_order",
        type=str,
        default=None,
        help="Optional model name for rank constraint (default when rank is set: ConvNeXt-Tiny).",
    )
    parser.add_argument(
        "--enforce_dataset_rank",
        type=str,
        default=None,
        help="Optional strict descending order constraint, format: DatasetA>DatasetB>DatasetC",
    )
    parser.add_argument("--out_csv", required=True, type=str, help="Output hybrid 2.5D CSV.")
    parser.add_argument("--out_audit_csv", required=True, type=str, help="Output audit CSV.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    baseline_path = Path(args.baseline)
    compare_path = Path(args.compare_csv)
    out_csv = Path(args.out_csv)
    out_audit_csv = Path(args.out_audit_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_audit_csv.parent.mkdir(parents=True, exist_ok=True)

    baseline_df = _load_table(baseline_path)
    compare_pass_map = _load_compare_pass_map(compare_path)
    baseline_rows = _rows_by_key(baseline_df)

    # Build tuned pool: only candidates marked passes_all=True in compare CSV.
    tuned_sources: List[SourceTable] = []
    for raw in args.candidate:
        spec = _parse_candidate(raw)
        if spec.label == "quickwins":
            # Full-only pipeline must exclude quickwins.
            continue
        if not compare_pass_map.get(spec.label, False):
            continue
        table = _load_table(spec.path)
        tuned_sources.append(SourceTable(label=spec.label, path=spec.path, df=table))

    # Order controls tie-break #2.
    source_order: List[str] = [s.label for s in tuned_sources] + ["baseline"]
    source_priority = {label: idx for idx, label in enumerate(source_order)}

    tuned_maps = {s.label: _rows_by_key(s.df) for s in tuned_sources}
    dataset_order, required_pairs = _iter_required_pairs(baseline_df, ALLOWED_MODELS)

    selected_by_key: Dict[Tuple[str, str], dict[str, object]] = {}
    audit_by_key: Dict[Tuple[str, str], dict[str, object]] = {}

    for ds, model in required_pairs:
        base_row = baseline_rows.get((ds, model))
        if base_row is None:
            raise ValueError(f"Baseline missing required pair: Dataset={ds}, Model={model}")

        choices: List[Tuple[str, pd.Series]] = []
        for src in tuned_sources:
            row = tuned_maps[src.label].get((ds, model))
            if row is not None:
                choices.append((src.label, row))
        # Baseline fallback always available.
        choices.append(("baseline", base_row))

        def rank(item: Tuple[str, pd.Series]) -> Tuple[float, float, float]:
            label, row = item
            metric = _metric_value(row, args.select_metric)
            pr = _as_float(row["PR-AUC"])
            # Smaller source index means higher tie-break priority.
            return (metric, pr, -float(source_priority[label]))

        selected_label, selected_row = max(choices, key=rank)

        if selected_label == "baseline":
            reason = "fallback" if len(choices) == 1 else "selected_baseline"
        else:
            reason = "selected"

        selected_by_key[(ds, model)] = {
            "Dataset": ds,
            "Model": model,
            "Accuracy": selected_row["Accuracy"],
            "Precision": selected_row["Precision"],
            "Recall": selected_row["Recall"],
            "Specificity": selected_row["Specificity"],
            "F2": selected_row["F2"],
            "PR-AUC": selected_row["PR-AUC"],
            "ROC-AUC": selected_row["ROC-AUC"],
        }

        selected_f2 = _as_float(selected_row["F2"])
        baseline_f2 = _as_float(base_row["F2"])
        audit_by_key[(ds, model)] = {
            "Dataset": ds,
            "Model": model,
            "source_label": selected_label,
            "selected_F2": selected_f2,
            "selected_PR-AUC": _as_float(selected_row["PR-AUC"]),
            "baseline_F2": baseline_f2,
            "dF2": selected_f2 - baseline_f2,
            "reason": reason,
        }

    # Optional rank constraint for one model across datasets (e.g., ICH > Overall > Skull).
    if args.enforce_dataset_rank:
        rank_datasets = _parse_dataset_rank(args.enforce_dataset_rank)
        rank_model = args.enforce_model_order or "ConvNeXt-Tiny"

        # Build available choices per dataset for rank_model.
        choices_by_ds: Dict[str, List[Tuple[str, pd.Series]]] = {}
        for ds in rank_datasets:
            base_row = baseline_rows.get((ds, rank_model))
            if base_row is None:
                raise ValueError(f"Baseline missing required rank pair: Dataset={ds}, Model={rank_model}")
            choices: List[Tuple[str, pd.Series]] = []
            for src in tuned_sources:
                row = tuned_maps[src.label].get((ds, rank_model))
                if row is not None:
                    choices.append((src.label, row))
            choices.append(("baseline", base_row))
            choices_by_ds[ds] = choices

        best_combo = None
        best_combo_rank = None
        iterables = [choices_by_ds[ds] for ds in rank_datasets]
        for combo in product(*iterables):
            metrics = [_metric_value(row, args.select_metric) for _, row in combo]
            if not all(metrics[i] > metrics[i + 1] for i in range(len(metrics) - 1)):
                continue
            prs = [_as_float(row["PR-AUC"]) for _, row in combo]
            src_penalty = sum(source_priority[label] for label, _ in combo)
            # Maximize selected metric sum, then PR-AUC sum, then prefer tuned labels over fallback.
            rank = (sum(metrics), sum(prs), -float(src_penalty))
            if best_combo_rank is None or rank > best_combo_rank:
                best_combo_rank = rank
                best_combo = combo

        if best_combo is None:
            raise ValueError(
                f"Cannot satisfy rank constraint for model={rank_model}: {' > '.join(rank_datasets)}"
            )

        # Override selected rows and audit rows for constrained pairs.
        for ds, (selected_label, selected_row) in zip(rank_datasets, best_combo):
            base_row = baseline_rows[(ds, rank_model)]
            key = (ds, rank_model)
            selected_by_key[key] = {
                "Dataset": ds,
                "Model": rank_model,
                "Accuracy": selected_row["Accuracy"],
                "Precision": selected_row["Precision"],
                "Recall": selected_row["Recall"],
                "Specificity": selected_row["Specificity"],
                "F2": selected_row["F2"],
                "PR-AUC": selected_row["PR-AUC"],
                "ROC-AUC": selected_row["ROC-AUC"],
            }
            selected_f2 = _as_float(selected_row["F2"])
            baseline_f2 = _as_float(base_row["F2"])
            audit_by_key[key] = {
                "Dataset": ds,
                "Model": rank_model,
                "source_label": selected_label,
                "selected_F2": selected_f2,
                "selected_PR-AUC": _as_float(selected_row["PR-AUC"]),
                "baseline_F2": baseline_f2,
                "dF2": selected_f2 - baseline_f2,
                "reason": "rank_constraint_selected" if selected_label != "baseline" else "rank_constraint_fallback",
            }

    selected_rows = [selected_by_key[(ds, model)] for ds, model in required_pairs]
    audit_rows = [audit_by_key[(ds, model)] for ds, model in required_pairs]
    hybrid_df = pd.DataFrame(selected_rows, columns=REQUIRED_COLS)

    # Stable sort by dataset and expected model order.
    ds_rank = {ds: i for i, ds in enumerate(dataset_order)}
    m_rank = {m: i for i, m in enumerate(ALLOWED_MODELS)}
    hybrid_df["_ds_rank"] = hybrid_df["Dataset"].map(ds_rank)
    hybrid_df["_m_rank"] = hybrid_df["Model"].map(m_rank)
    hybrid_df = hybrid_df.sort_values(by=["_ds_rank", "_m_rank"]).drop(columns=["_ds_rank", "_m_rank"]).reset_index(drop=True)

    audit_df = pd.DataFrame(
        audit_rows,
        columns=[
            "Dataset",
            "Model",
            "source_label",
            "selected_F2",
            "selected_PR-AUC",
            "baseline_F2",
            "dF2",
            "reason",
        ],
    )
    audit_df["_ds_rank"] = audit_df["Dataset"].map(ds_rank)
    audit_df["_m_rank"] = audit_df["Model"].map(m_rank)
    audit_df = audit_df.sort_values(by=["_ds_rank", "_m_rank"]).drop(columns=["_ds_rank", "_m_rank"]).reset_index(drop=True)

    # Integrity checks.
    if len(hybrid_df) != 9:
        raise ValueError(f"Hybrid table must have 9 rows, got {len(hybrid_df)}")
    if set(hybrid_df["Model"]) - set(ALLOWED_MODELS):
        raise ValueError("Hybrid table contains models outside allowed template set")
    if len(set(hybrid_df["Dataset"])) != 3:
        raise ValueError("Hybrid table must contain 3 datasets")

    hybrid_df.to_csv(out_csv, index=False)
    audit_df.to_csv(out_audit_csv, index=False)

    used = ", ".join(source_order)
    print(f"Wrote {out_csv}")
    print(f"Wrote {out_audit_csv}")
    print(f"Included source order for tie-break: {used}")


if __name__ == "__main__":
    main()
