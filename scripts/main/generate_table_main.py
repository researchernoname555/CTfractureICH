from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate compact main table from ensemble metrics.")
    p.add_argument("--outputs", type=str, default="outputs_tta")
    p.add_argument("--out_csv", type=str, default="outputs_tta/table_main.csv")
    p.add_argument("--out_md", type=str, default="outputs_tta/table_main.md")
    return p.parse_args()


def parse_name(name: str) -> tuple[str, str]:
    # expected: ensemble_benchmark_<model>_2p5d_<dataset>_newds_tta
    clean = name.replace("ensemble_", "").replace("_tta", "")
    parts = clean.split("_")
    model = "unknown"
    dataset = "unknown"
    if "benchmark" in parts:
        i = parts.index("benchmark")
        if "2p5d" in parts:
            j = parts.index("2p5d")
            if i + 1 < j:
                model = "_".join(parts[i + 1 : j])
        elif i + 1 < len(parts):
            model = parts[i + 1]
    if "newds" in parts:
        j = parts.index("newds")
        if "2p5d" in parts:
            i = parts.index("2p5d")
            if i + 1 < j:
                dataset = "_".join(parts[i + 1 : j])
        elif j - 1 >= 0:
            dataset = parts[j - 1]
    elif "splitv2" in parts:
        j = parts.index("splitv2")
        if j - 1 >= 0:
            dataset = parts[j - 1]
    return model, dataset


def main() -> None:
    args = parse_args()
    out_root = Path(args.outputs)
    rows: list[dict[str, object]] = []

    for metrics_path in sorted(out_root.glob("ensemble_*_tta/metrics.json")):
        metrics = json.loads(metrics_path.read_text())
        model, dataset = parse_name(metrics_path.parent.name)
        test = metrics.get("test", {})
        rows.append(
            {
                "ensemble": metrics_path.parent.name,
                "model": model,
                "dataset": dataset,
                "f2": test.get("f2"),
                "recall": test.get("recall"),
                "specificity": test.get("specificity"),
                "pr_auc": test.get("pr_auc"),
                "roc_auc": test.get("roc_auc"),
                "best_threshold": metrics.get("best_threshold"),
                "runs": len(metrics.get("runs", [])),
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["dataset", "f2"], ascending=[True, False]).reset_index(drop=True)

    out_csv = Path(args.out_csv)
    out_md = Path(args.out_md)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    out_md.write_text(df.to_markdown(index=False) + "\n")
    print(f"saved: {out_csv}")
    print(f"saved: {out_md}")


if __name__ == "__main__":
    main()
