from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import pandas as pd


PAPER_TO_TOKEN_DATASET = {
    "Overall Windowed CT": "overall",
    "Skull Windowed CT": "skull",
    "Brain-Skull-ICH": "ich",
}

PAPER_TO_AUDIT_DATASET = {
    "Overall Windowed CT": "Windowing-Overall",
    "Skull Windowed CT": "Windowing-Skull",
    "Brain-Skull-ICH": "Brain-Bone-ICH",
}

MODEL_TO_TOKEN = {
    "ResNet-50": "resnet50",
    "VGG-16": "vgg16",
    "ConvNeXt-Tiny": "convnext_tiny",
    "Swin-T": "swin_t",
}

METRIC_KEYS = {
    "Accuracy": "accuracy",
    "Precision": "precision",
    "Sensitivity": "recall",
    "Specificity": "specificity",
    "F2": "f2",
    "PR-AUC": "pr_auc",
    "ROC-AUC": "roc_auc",
}


@dataclass
class RunMetric:
    source_alias: str
    family: str
    dataset_token: str
    model_token: str
    seed: int
    metrics: Dict[str, float]


def _fmt_float(v: float | None, decimals: int) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "-"
    return f"{float(v):.{decimals}f}"


def _fmt_mean_std(mean: float | None, std: float | None, decimals: int) -> str:
    if mean is None or std is None:
        return "-"
    return f"{_fmt_float(mean, decimals)} +/- {_fmt_float(std, decimals)}"


def _safe_float(v: object) -> float | None:
    try:
        x = float(v)
    except Exception:
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return x


def _infer_model_token(prefix: str) -> str | None:
    for token in sorted(MODEL_TO_TOKEN.values(), key=len, reverse=True):
        if token in prefix:
            return token
    return None


def _collect_runs(source_alias: str, root_dir: Path) -> List[RunMetric]:
    out: List[RunMetric] = []
    if not root_dir.exists():
        return out

    seed_re = re.compile(r"_s(\d+)_")
    ds_suffixes = ["overall_newds", "skull_newds", "ich_newds"]

    for run_dir in sorted(root_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        name = run_dir.name
        m = seed_re.search(name)
        if not m:
            continue
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.exists():
            continue

        seed = int(m.group(1))
        prefix = name[: m.start()]
        dataset_token = None
        for suffix in ds_suffixes:
            if prefix.endswith("_" + suffix):
                dataset_token = suffix.split("_")[0]
                break
        if dataset_token is None:
            continue

        model_token = _infer_model_token(prefix)
        if model_token is None:
            continue

        try:
            payload = json.loads(metrics_path.read_text())
            test_metrics = payload.get("test", {})
            if not isinstance(test_metrics, dict):
                continue
            parsed = {k: _safe_float(v) for k, v in test_metrics.items()}
            out.append(
                RunMetric(
                    source_alias=source_alias,
                    family=prefix,
                    dataset_token=dataset_token,
                    model_token=model_token,
                    seed=seed,
                    metrics={k: v for k, v in parsed.items() if v is not None},
                )
            )
        except Exception:
            continue
    return out


def _pick_family(rows: List[RunMetric]) -> str:
    # Prefer family with most unique seeds; tie-break by lexical order.
    stats: Dict[str, set[int]] = {}
    for r in rows:
        stats.setdefault(r.family, set()).add(r.seed)
    ranked = sorted(stats.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    return ranked[0][0]


def _mean_std(values: List[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    if len(values) == 1:
        return float(values[0]), 0.0
    s = pd.Series(values, dtype=float)
    return float(s.mean()), float(s.std(ddof=1))


def _to_markdown(df: pd.DataFrame) -> str:
    headers = list(df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")
    return "\n".join(lines) + "\n"


def _to_latex(df: pd.DataFrame, caption: str, label: str) -> str:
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

    groups = list(dict.fromkeys(df["Dataset"].tolist()))
    for gi, dataset in enumerate(groups):
        sub = df[df["Dataset"] == dataset].reset_index(drop=True)
        if len(sub) != 4:
            raise ValueError(f"Expected 4 rows per dataset, got {len(sub)} for {dataset}")

        r0 = sub.iloc[0]
        lines.append(
            f"\\multirow{{4}}{{*}}{{{dataset}}} & \\multirow{{3}}{{*}}{{3-slices (stacking)}} & {r0['Model']} & {r0['Accuracy']} & {r0['Precision']} & {r0['Sensitivity']} & {r0['Specificity']} & {r0['F2']} \\\\"
        )
        for idx in [1, 2]:
            r = sub.iloc[idx]
            lines.append(
                f" &  & {r['Model']} & {r['Accuracy']} & {r['Precision']} & {r['Sensitivity']} & {r['Specificity']} & {r['F2']} \\\\"
            )
        r3 = sub.iloc[3]
        lines.append(
            f" & 1-slice & {r3['Model']} & {r3['Accuracy']} & {r3['Precision']} & {r3['Sensitivity']} & {r3['Specificity']} & {r3['F2']} \\\\"
        )
        if gi != len(groups) - 1:
            lines.append("\\midrule")

    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate MICCAI Table 1 with mean+/-std across seeds from multiseed outputs."
    )
    parser.add_argument("--miccai_table_csv", required=True, type=str, help="12-row MICCAI table to follow (Dataset/Input CT/Model).")
    parser.add_argument("--audit_2p5d_csv", required=True, type=str, help="9-row 2.5D audit table with source_label.")
    parser.add_argument("--root_1d_baseline", required=True, type=str, help="Root directory of 1D multiseed runs.")
    parser.add_argument("--root_2p5d_baseline", required=True, type=str, help="Root directory of baseline 2.5D multiseed runs.")
    parser.add_argument("--root_2p5d_quickwins", default=None, type=str, help="Root directory of quickwins 2.5D runs.")
    parser.add_argument("--root_2p5d_medium", default=None, type=str, help="Root directory of medium 2.5D runs.")
    parser.add_argument("--root_2p5d_hard", default=None, type=str, help="Root directory of hard 2.5D runs.")
    parser.add_argument("--root_2p5d_hard_hnm", default=None, type=str, help="Root directory of hard_hnm 2.5D runs.")
    parser.add_argument("--out_prefix", required=True, type=str, help="Output prefix for .csv/.md/.tex and _numeric.csv")
    parser.add_argument("--decimals", default=4, type=int)
    parser.add_argument(
        "--caption",
        default="Subject-independent slice-level fracture classification performance (mean +/- std across seeds).",
        type=str,
    )
    parser.add_argument("--label", default="table:results_independence_meanstd", type=str)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    miccai_table = pd.read_csv(args.miccai_table_csv)
    audit = pd.read_csv(args.audit_2p5d_csv)

    needed_miccai = {"Dataset", "Input CT", "Model"}
    if needed_miccai - set(miccai_table.columns):
        raise ValueError(f"miccai_table_csv must include columns {sorted(needed_miccai)}")

    needed_audit = {"Dataset", "Model", "source_label"}
    if needed_audit - set(audit.columns):
        raise ValueError(f"audit_2p5d_csv must include columns {sorted(needed_audit)}")

    source_roots = {
        "baseline_1d": Path(args.root_1d_baseline),
        "baseline_2p5d": Path(args.root_2p5d_baseline),
        "quickwins_2p5d": Path(args.root_2p5d_quickwins) if args.root_2p5d_quickwins else None,
        "medium_2p5d": Path(args.root_2p5d_medium) if args.root_2p5d_medium else None,
        "hard_2p5d": Path(args.root_2p5d_hard) if args.root_2p5d_hard else None,
        "hard_hnm_2p5d": Path(args.root_2p5d_hard_hnm) if args.root_2p5d_hard_hnm else None,
    }

    all_runs: List[RunMetric] = []
    all_runs.extend(_collect_runs("baseline_1d", source_roots["baseline_1d"]))
    all_runs.extend(_collect_runs("baseline_2p5d", source_roots["baseline_2p5d"]))
    if source_roots["quickwins_2p5d"] is not None:
        all_runs.extend(_collect_runs("quickwins_2p5d", source_roots["quickwins_2p5d"]))
    if source_roots["medium_2p5d"] is not None:
        all_runs.extend(_collect_runs("medium_2p5d", source_roots["medium_2p5d"]))
    if source_roots["hard_2p5d"] is not None:
        all_runs.extend(_collect_runs("hard_2p5d", source_roots["hard_2p5d"]))
    if source_roots["hard_hnm_2p5d"] is not None:
        all_runs.extend(_collect_runs("hard_hnm_2p5d", source_roots["hard_hnm_2p5d"]))

    if not all_runs:
        raise ValueError("No per-seed metrics.json runs found.")

    audit_map = {
        (str(r["Dataset"]), str(r["Model"])): str(r["source_label"])
        for _, r in audit.iterrows()
    }

    source_alias_map = {
        "baseline": "baseline_2p5d",
        "quickwins": "quickwins_2p5d",
        "medium": "medium_2p5d",
        "hard": "hard_2p5d",
        "hard_hnm": "hard_hnm_2p5d",
    }

    numeric_rows: List[Dict[str, object]] = []
    printable_rows: List[Dict[str, object]] = []

    for _, row in miccai_table.iterrows():
        dataset_paper = str(row["Dataset"])
        input_ct = str(row["Input CT"])
        model_name = str(row["Model"])

        ds_token = PAPER_TO_TOKEN_DATASET.get(dataset_paper)
        if ds_token is None:
            raise ValueError(f"Unknown paper Dataset value: {dataset_paper}")
        model_token = MODEL_TO_TOKEN.get(model_name)
        if model_token is None:
            raise ValueError(f"Unknown Model value: {model_name}")

        if input_ct == "1-slice":
            source_alias = "baseline_1d"
        else:
            audit_ds = PAPER_TO_AUDIT_DATASET.get(dataset_paper)
            if audit_ds is None:
                raise ValueError(f"No mapping to audit dataset for: {dataset_paper}")
            source_label = audit_map.get((audit_ds, model_name))
            if source_label is None:
                raise ValueError(f"Missing audit source_label for ({audit_ds}, {model_name})")
            source_alias = source_alias_map.get(source_label)
            if source_alias is None:
                raise ValueError(f"Unsupported source_label in audit: {source_label}")

        candidates = [
            r
            for r in all_runs
            if r.source_alias == source_alias and r.dataset_token == ds_token and r.model_token == model_token
        ]
        if not candidates:
            raise ValueError(
                f"No seed runs found for Dataset={dataset_paper}, Model={model_name}, source={source_alias}"
            )

        family = _pick_family(candidates)
        chosen = [r for r in candidates if r.family == family]

        values: Dict[str, List[float]] = {k: [] for k in METRIC_KEYS.values()}
        seeds = sorted({r.seed for r in chosen})
        for item in chosen:
            for mk in METRIC_KEYS.values():
                val = item.metrics.get(mk)
                if val is not None:
                    values[mk].append(val)

        row_numeric: Dict[str, object] = {
            "Dataset": dataset_paper,
            "Input CT": input_ct,
            "Model": model_name,
            "source_alias": source_alias,
            "run_family": family,
            "n_seeds": len(seeds),
            "seeds": " ".join(str(x) for x in seeds),
        }
        row_print: Dict[str, object] = {
            "Dataset": dataset_paper,
            "Input CT": input_ct,
            "Model": model_name,
        }

        for pretty, metric_key in METRIC_KEYS.items():
            mean_v, std_v = _mean_std(values[metric_key])
            row_numeric[f"{pretty}_mean"] = mean_v
            row_numeric[f"{pretty}_std"] = std_v
            row_print[pretty] = _fmt_mean_std(mean_v, std_v, args.decimals)

        numeric_rows.append(row_numeric)
        printable_rows.append(row_print)

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    numeric_df = pd.DataFrame(numeric_rows)
    printable_df = pd.DataFrame(
        printable_rows,
        columns=["Dataset", "Input CT", "Model", "Accuracy", "Precision", "Sensitivity", "Specificity", "F2"],
    )

    numeric_csv = out_prefix.with_name(out_prefix.name + "_numeric").with_suffix(".csv")
    csv_path = out_prefix.with_suffix(".csv")
    md_path = out_prefix.with_suffix(".md")
    tex_path = out_prefix.with_suffix(".tex")

    numeric_df.to_csv(numeric_csv, index=False)
    printable_df.to_csv(csv_path, index=False)
    md_path.write_text(_to_markdown(printable_df))
    tex_path.write_text(_to_latex(printable_df, caption=args.caption, label=args.label))

    print(f"Wrote {numeric_csv}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print(f"Wrote {tex_path}")


if __name__ == "__main__":
    main()
