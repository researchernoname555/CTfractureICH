from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Organize experiment results into a table")
    parser.add_argument("--outputs", type=str, default="outputs")
    parser.add_argument("--out_csv", type=str, default="outputs/experiment_table.csv")
    parser.add_argument("--out_md", type=str, default="outputs/experiment_table.md")
    return parser.parse_args()


def _load_metrics(run_dir: Path) -> Optional[Dict[str, object]]:
    mpath = run_dir / "metrics.json"
    if not mpath.exists():
        return None
    return json.loads(mpath.read_text())


def _pick_latest(pattern: str, outputs: Path) -> Optional[Path]:
    matches = sorted(outputs.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0] if matches else None


def _pick_best_two_stream(outputs: Path) -> Optional[Path]:
    best = None
    best_f2 = -1.0
    for r in outputs.glob("two_stream_best_v2_s*"):
        m = _load_metrics(r)
        if not m:
            continue
        f2 = m.get("patient_level", {}).get("val", {}).get("max", {}).get("f2")
        if f2 is None:
            f2 = m.get("val", {}).get("f2")
        if f2 is None:
            continue
        if f2 > best_f2:
            best_f2 = float(f2)
            best = r
    return best


def _extract_row(name: str, run_dir: Path, metrics: Dict[str, object]) -> Dict[str, object]:
    test = metrics.get("test", {})
    patient = metrics.get("patient_level", {}).get("test", {}).get("max", {})
    return {
        "name": name,
        "run": run_dir.name,
        "test_f2": test.get("f2"),
        "test_roc_auc": test.get("roc_auc"),
        "test_pr_auc": test.get("pr_auc"),
        "patient_test_f2_max": patient.get("f2"),
    }


def main() -> None:
    args = parse_args()
    outputs = Path(args.outputs)

    rows: List[Dict[str, object]] = []

    baseline = _pick_latest("benchmark_resnet50_2p5d_*", outputs)
    if baseline:
        m = _load_metrics(baseline)
        if m:
            rows.append(_extract_row("Baseline ResNet50-2.5D", baseline, m))

    best_ts = _pick_best_two_stream(outputs)
    if best_ts:
        m = _load_metrics(best_ts)
        if m:
            rows.append(_extract_row("Two-stream best (multiseed)", best_ts, m))

    ts_2d = _pick_latest("two_stream_best_v2_2d_*", outputs)
    if ts_2d:
        m = _load_metrics(ts_2d)
        if m:
            rows.append(_extract_row("Two-stream 2D", ts_2d, m))

    fusion_patterns: List[Tuple[str, str]] = [
        ("two_stream_fusion_concat_*", "Fusion concat"),
        ("two_stream_fusion_sum_*", "Fusion sum"),
        ("two_stream_fusion_gated_concat_*", "Fusion gated concat"),
        ("two_stream_fusion_gated_sum_*", "Fusion gated sum"),
    ]
    for pattern, label in fusion_patterns:
        run_dir = _pick_latest(pattern, outputs)
        if not run_dir:
            continue
        m = _load_metrics(run_dir)
        if m:
            rows.append(_extract_row(label, run_dir, m))

    df = pd.DataFrame(rows)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    out_md = Path(args.out_md)
    if not df.empty:
        out_md.write_text(df.to_markdown(index=False))
    print(f"Saved experiment table to {out_csv} and {out_md}")


if __name__ == "__main__":
    main()
