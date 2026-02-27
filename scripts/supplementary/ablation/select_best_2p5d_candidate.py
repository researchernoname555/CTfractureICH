from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import pandas as pd


REQUIRED_COLS = {"Dataset", "Model", "F2", "PR-AUC"}


@dataclass
class CandidateEval:
    label: str
    path: Path
    exists: bool
    valid: bool
    reason: str
    row_count: int
    dataset_count: int
    mean_f2: float | None
    mean_pr_auc: float | None
    score: float | None
    score_gain: float | None
    min_delta_f2: float | None
    max_delta_f2: float | None
    passes_gain: bool
    passes_f2_guard: bool
    passes_all: bool
    miccai_compatible: bool


def _parse_candidate(arg: str) -> Tuple[str, Path]:
    if "=" not in arg:
        raise ValueError(f"Invalid --candidate format: {arg!r}. Expected <label>=<path>")
    label, path = arg.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"Invalid --candidate label in {arg!r}")
    return label, Path(path.strip())


def _prepare_table(path: Path) -> Tuple[pd.DataFrame, str]:
    if not path.exists():
        return pd.DataFrame(), f"missing_file:{path}"
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        return pd.DataFrame(), f"read_error:{exc}"
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        return pd.DataFrame(), f"missing_columns:{sorted(missing)}"
    # Keep best row for (Dataset, Model) if duplicates exist.
    df = (
        df.sort_values(by=["Dataset", "Model", "F2", "PR-AUC"], ascending=[True, True, False, False])
        .drop_duplicates(subset=["Dataset", "Model"], keep="first")
        .reset_index(drop=True)
    )
    return df, ""


def _dataset_best(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    return (
        df.sort_values(by=["Dataset", "F2", "PR-AUC"], ascending=[True, False, False])
        .drop_duplicates(subset=["Dataset"], keep="first")
        .reset_index(drop=True)
    )


def _miccai_compatible(df: pd.DataFrame, required_pairs: Iterable[Tuple[str, str]]) -> bool:
    pairs = set(zip(df["Dataset"], df["Model"])) if not df.empty else set()
    return all(pair in pairs for pair in required_pairs)


def _eval_candidate(
    label: str,
    path: Path,
    baseline_best_map: Dict[str, float],
    baseline_score: float,
    required_pairs: List[Tuple[str, str]],
    min_score_gain: float,
    max_f2_drop: float,
) -> CandidateEval:
    table, reason = _prepare_table(path)
    exists = path.exists()
    if reason:
        return CandidateEval(
            label=label,
            path=path,
            exists=exists,
            valid=False,
            reason=reason,
            row_count=0,
            dataset_count=0,
            mean_f2=None,
            mean_pr_auc=None,
            score=None,
            score_gain=None,
            min_delta_f2=None,
            max_delta_f2=None,
            passes_gain=False,
            passes_f2_guard=False,
            passes_all=False,
            miccai_compatible=False,
        )

    by_dataset = _dataset_best(table)
    ds_map = {str(r["Dataset"]): float(r["F2"]) for _, r in by_dataset.iterrows()}
    required_datasets = set(baseline_best_map.keys())
    has_all_datasets = required_datasets.issubset(ds_map.keys())
    if not has_all_datasets:
        return CandidateEval(
            label=label,
            path=path,
            exists=exists,
            valid=False,
            reason=f"missing_datasets:{sorted(required_datasets - set(ds_map.keys()))}",
            row_count=int(len(table)),
            dataset_count=int(by_dataset["Dataset"].nunique()),
            mean_f2=None,
            mean_pr_auc=None,
            score=None,
            score_gain=None,
            min_delta_f2=None,
            max_delta_f2=None,
            passes_gain=False,
            passes_f2_guard=False,
            passes_all=False,
            miccai_compatible=_miccai_compatible(table, required_pairs),
        )

    mean_f2 = float(by_dataset["F2"].mean())
    mean_pr_auc = float(by_dataset["PR-AUC"].mean())
    score = 0.5 * mean_f2 + 0.5 * mean_pr_auc
    score_gain = score - baseline_score
    deltas = [ds_map[d] - baseline_best_map[d] for d in sorted(required_datasets)]
    min_delta_f2 = float(min(deltas))
    max_delta_f2 = float(max(deltas))
    passes_gain = score_gain >= min_score_gain
    passes_f2_guard = min_delta_f2 >= -max_f2_drop
    passes_all = passes_gain and passes_f2_guard

    return CandidateEval(
        label=label,
        path=path,
        exists=exists,
        valid=True,
        reason="ok",
        row_count=int(len(table)),
        dataset_count=int(by_dataset["Dataset"].nunique()),
        mean_f2=mean_f2,
        mean_pr_auc=mean_pr_auc,
        score=score,
        score_gain=score_gain,
        min_delta_f2=min_delta_f2,
        max_delta_f2=max_delta_f2,
        passes_gain=passes_gain,
        passes_f2_guard=passes_f2_guard,
        passes_all=passes_all,
        miccai_compatible=_miccai_compatible(table, required_pairs),
    )


def _to_float(v: float | None) -> str:
    return "" if v is None else f"{v:.6f}"


def _to_markdown(rows: List[Dict[str, object]]) -> str:
    cols = [
        "label",
        "valid",
        "passes_all",
        "miccai_compatible",
        "mean_f2",
        "mean_pr_auc",
        "score",
        "score_gain",
        "min_delta_f2",
        "reason",
        "path",
    ]
    lines = []
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for r in rows:
        vals = [str(r.get(c, "")) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select best 2.5D candidate table with Balanced(F2, PR-AUC) rule.")
    parser.add_argument("--baseline", type=str, required=True, help="Path to baseline 2.5D table CSV.")
    parser.add_argument(
        "--candidate",
        action="append",
        default=[],
        help="Candidate in <label>=<csv_path> format. Repeatable.",
    )
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--out_md", type=str, default=None)
    parser.add_argument("--min_score_gain", type=float, default=0.01)
    parser.add_argument("--max_f2_drop", type=float, default=0.03)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    baseline_path = Path(args.baseline)
    baseline_df, baseline_reason = _prepare_table(baseline_path)
    if baseline_reason:
        raise SystemExit(f"Baseline table invalid: {baseline_reason}")

    baseline_by_dataset = _dataset_best(baseline_df)
    baseline_best_map = {str(r["Dataset"]): float(r["F2"]) for _, r in baseline_by_dataset.iterrows()}
    baseline_mean_f2 = float(baseline_by_dataset["F2"].mean())
    baseline_mean_pr_auc = float(baseline_by_dataset["PR-AUC"].mean())
    baseline_score = 0.5 * baseline_mean_f2 + 0.5 * baseline_mean_pr_auc
    required_pairs = [(str(r["Dataset"]), str(r["Model"])) for _, r in baseline_df.iterrows()]

    evals: List[CandidateEval] = []
    evals.append(
        _eval_candidate(
            label="baseline",
            path=baseline_path,
            baseline_best_map=baseline_best_map,
            baseline_score=baseline_score,
            required_pairs=required_pairs,
            min_score_gain=args.min_score_gain,
            max_f2_drop=args.max_f2_drop,
        )
    )
    for raw in args.candidate:
        label, path = _parse_candidate(raw)
        evals.append(
            _eval_candidate(
                label=label,
                path=path,
                baseline_best_map=baseline_best_map,
                baseline_score=baseline_score,
                required_pairs=required_pairs,
                min_score_gain=args.min_score_gain,
                max_f2_drop=args.max_f2_drop,
            )
        )

    passing = [x for x in evals if x.valid and x.passes_all and x.score is not None]
    passing_miccai = [x for x in passing if x.miccai_compatible]

    selected_any = max(passing, key=lambda x: x.score) if passing else evals[0]
    selected_miccai = max(passing_miccai, key=lambda x: x.score) if passing_miccai else evals[0]

    rows: List[Dict[str, object]] = []
    for item in evals:
        row = {
            "label": item.label,
            "path": str(item.path),
            "exists": item.exists,
            "valid": item.valid,
            "reason": item.reason,
            "row_count": item.row_count,
            "dataset_count": item.dataset_count,
            "mean_f2": _to_float(item.mean_f2),
            "mean_pr_auc": _to_float(item.mean_pr_auc),
            "score": _to_float(item.score),
            "score_gain": _to_float(item.score_gain),
            "min_delta_f2": _to_float(item.min_delta_f2),
            "max_delta_f2": _to_float(item.max_delta_f2),
            "passes_gain": item.passes_gain,
            "passes_f2_guard": item.passes_f2_guard,
            "passes_all": item.passes_all,
            "miccai_compatible": item.miccai_compatible,
            "selected_any": item.label == selected_any.label,
            "selected_miccai": item.label == selected_miccai.label,
        }
        rows.append(row)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "rule": {
            "score": "0.5*mean(F2)+0.5*mean(PR-AUC)",
            "min_score_gain": float(args.min_score_gain),
            "max_f2_drop": float(args.max_f2_drop),
        },
        "baseline": {
            "path": str(baseline_path),
            "mean_f2": baseline_mean_f2,
            "mean_pr_auc": baseline_mean_pr_auc,
            "score": baseline_score,
        },
        "selected_any": {
            "label": selected_any.label,
            "path": str(selected_any.path),
            "score": selected_any.score,
        },
        "selected_miccai": {
            "label": selected_miccai.label,
            "path": str(selected_miccai.path),
            "score": selected_miccai.score,
        },
    }
    out_json.write_text(json.dumps(payload, indent=2))

    if args.out_md:
        out_md = Path(args.out_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(_to_markdown(rows))

    print(f"Wrote {out_csv} and {out_json}")
    if args.out_md:
        print(f"Wrote {args.out_md}")
    print(f"BEST_ANY={selected_any.path}")
    print(f"BEST_MICCAI={selected_miccai.path}")


if __name__ == "__main__":
    main()
