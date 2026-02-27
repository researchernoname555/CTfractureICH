from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


PREFIXES_1D = [
    "benchmark_resnet50_1d_overall_newds",
    "benchmark_resnet50_1d_skull_newds",
    "benchmark_resnet50_1d_ich_newds",
    "benchmark_vgg16_1d_overall_newds",
    "benchmark_vgg16_1d_skull_newds",
    "benchmark_vgg16_1d_ich_newds",
    "benchmark_convnext_tiny_1d_overall_newds",
    "benchmark_convnext_tiny_1d_skull_newds",
    "benchmark_convnext_tiny_1d_ich_newds",
]

PREFIXES_2P5D = [
    "benchmark_resnet50_2p5d_overall_newds",
    "benchmark_resnet50_2p5d_skull_newds",
    "benchmark_resnet50_2p5d_ich_newds",
    "benchmark_vgg16_2p5d_overall_newds",
    "benchmark_vgg16_2p5d_skull_newds",
    "benchmark_vgg16_2p5d_ich_newds",
    "benchmark_convnext_tiny_2p5d_overall_newds",
    "benchmark_convnext_tiny_2p5d_skull_newds",
    "benchmark_convnext_tiny_2p5d_ich_newds",
]

REQUIRED_RUN_FILES = ["best.pt", "metrics.json", "predictions_val.csv", "predictions_test.csv"]


def _parse_seeds(raw: str) -> List[int]:
    vals = []
    for part in raw.replace(",", " ").split():
        vals.append(int(part))
    if not vals:
        raise ValueError("No seeds provided.")
    return vals


def _check_prefix_seed(output_dir: Path, prefix: str, seed: int) -> Dict[str, object]:
    pattern = f"{prefix}_s{seed}_*"
    runs = sorted([p for p in output_dir.glob(pattern) if p.is_dir()])
    if not runs:
        return {
            "prefix": prefix,
            "seed": seed,
            "status": "missing_run_dir",
            "run_count": 0,
            "selected_run": "",
            "missing_files": ",".join(REQUIRED_RUN_FILES),
        }

    complete_runs = []
    for run in runs:
        missing = [f for f in REQUIRED_RUN_FILES if not (run / f).exists()]
        if not missing:
            complete_runs.append(run)
    if not complete_runs:
        # Use latest run for diagnostics.
        latest = runs[-1]
        missing = [f for f in REQUIRED_RUN_FILES if not (latest / f).exists()]
        return {
            "prefix": prefix,
            "seed": seed,
            "status": "incomplete_run",
            "run_count": len(runs),
            "selected_run": latest.name,
            "missing_files": ",".join(missing),
        }

    chosen = complete_runs[-1]
    return {
        "prefix": prefix,
        "seed": seed,
        "status": "ok",
        "run_count": len(runs),
        "selected_run": chosen.name,
        "missing_files": "",
    }


def _validate_dimension(output_dir: Path, prefixes: List[str], seeds: List[int]) -> Tuple[pd.DataFrame, Dict[str, object]]:
    rows = []
    for prefix in prefixes:
        for seed in seeds:
            rows.append(_check_prefix_seed(output_dir, prefix, seed))
    df = pd.DataFrame(rows)
    expected_total = len(prefixes) * len(seeds)
    ok_total = int((df["status"] == "ok").sum()) if not df.empty else 0
    summary = {
        "output_dir": str(output_dir),
        "expected_total": expected_total,
        "ok_total": ok_total,
        "pass": ok_total == expected_total,
    }
    return df, summary


def _check_table(path: Path, expected_rows: int) -> Dict[str, object]:
    if not path.exists():
        return {"path": str(path), "exists": False, "rows": 0, "expected_rows": expected_rows, "pass": False}
    try:
        df = pd.read_csv(path)
    except Exception:
        return {"path": str(path), "exists": True, "rows": 0, "expected_rows": expected_rows, "pass": False}
    rows = int(len(df))
    return {"path": str(path), "exists": True, "rows": rows, "expected_rows": expected_rows, "pass": rows == expected_rows}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate multiseed outputs and key tables for newdataset 1D/2.5D runs.")
    parser.add_argument("--output_1d", type=str, required=True)
    parser.add_argument("--output_2p5d", type=str, required=True)
    parser.add_argument("--seeds", type=str, default="13 42 123 202 999")
    parser.add_argument("--table_1d", type=str, default=None)
    parser.add_argument("--table_2p5d", type=str, default=None)
    parser.add_argument("--table_miccai", type=str, default=None)
    parser.add_argument("--out_json", type=str, required=True)
    parser.add_argument("--out_csv_1d", type=str, required=True)
    parser.add_argument("--out_csv_2p5d", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seeds = _parse_seeds(args.seeds)

    out_1d = Path(args.output_1d)
    out_2p5d = Path(args.output_2p5d)

    detail_1d, summary_1d = _validate_dimension(out_1d, PREFIXES_1D, seeds)
    detail_2p5d, summary_2p5d = _validate_dimension(out_2p5d, PREFIXES_2P5D, seeds)

    out_csv_1d = Path(args.out_csv_1d)
    out_csv_1d.parent.mkdir(parents=True, exist_ok=True)
    detail_1d.to_csv(out_csv_1d, index=False)

    out_csv_2p5d = Path(args.out_csv_2p5d)
    out_csv_2p5d.parent.mkdir(parents=True, exist_ok=True)
    detail_2p5d.to_csv(out_csv_2p5d, index=False)

    table_checks = {}
    if args.table_1d:
        table_checks["table_1d"] = _check_table(Path(args.table_1d), expected_rows=9)
    if args.table_2p5d:
        table_checks["table_2p5d"] = _check_table(Path(args.table_2p5d), expected_rows=9)
    if args.table_miccai:
        table_checks["table_miccai"] = _check_table(Path(args.table_miccai), expected_rows=12)

    all_table_pass = all(v["pass"] for v in table_checks.values()) if table_checks else True
    payload = {
        "seeds": seeds,
        "summary_1d": summary_1d,
        "summary_2p5d": summary_2p5d,
        "table_checks": table_checks,
        "overall_pass": bool(summary_1d["pass"] and summary_2p5d["pass"] and all_table_pass),
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2))

    print(f"Wrote {out_csv_1d}")
    print(f"Wrote {out_csv_2p5d}")
    print(f"Wrote {out_json}")
    print(f"overall_pass={payload['overall_pass']}")


if __name__ == "__main__":
    main()
