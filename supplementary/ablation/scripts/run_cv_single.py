from __future__ import annotations

import argparse
import os
import subprocess
from pathlib import Path

import pandas as pd

try:
    from sklearn.model_selection import StratifiedGroupKFold
except Exception:  # pragma: no cover - optional
    StratifiedGroupKFold = None
from sklearn.model_selection import GroupKFold

from src.utils.io import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run group K-fold CV for single-stream model")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stratified", action="store_true", help="Use StratifiedGroupKFold when available")
    parser.add_argument("--tag", type=str, required=True, help="Dataset tag: raw/ppc/ich")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)

    root = Path(config["data"]["root"])
    train_csv = root / config["data"]["train_csv"]
    label_col = config["data"]["label_col"]
    group_col = config["data"]["group_col"]

    df = pd.read_csv(train_csv)
    labels = df[label_col].values
    groups = df[group_col].values

    out_root = Path(os.environ.get("OUTPUT_DIR", "outputs"))
    out_splits = out_root / f"cv_splits_{args.tag}"
    out_splits.mkdir(parents=True, exist_ok=True)

    if args.stratified and StratifiedGroupKFold is not None:
        splitter = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        split_iter = splitter.split(df, y=labels, groups=groups)
    else:
        splitter = GroupKFold(n_splits=args.folds)
        split_iter = splitter.split(df, groups=groups)

    for fold_idx, (train_idx, val_idx) in enumerate(split_iter):
        train_df = df.iloc[train_idx].reset_index(drop=True)
        val_df = df.iloc[val_idx].reset_index(drop=True)
        train_path = (out_splits / f"train_fold{fold_idx}.csv").resolve()
        val_path = (out_splits / f"val_fold{fold_idx}.csv").resolve()
        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)

        run_name = f"cv_{args.tag}_fold{fold_idx}"
        cmd = [
            "python3",
            "-m",
            "src.train",
            "--config",
            args.config,
            "--seed",
            str(args.seed + fold_idx),
            "--run_name",
            run_name,
            "--train_csv",
            str(train_path),
            "--val_csv",
            str(val_path),
        ]
        print("Running:", " ".join(cmd))
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
