from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupKFold

try:
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:  # pragma: no cover
    StratifiedGroupKFold = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run group K-fold CV for two-stream model")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stratified", action="store_true", help="Use StratifiedGroupKFold when available")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config)
    project_root = config_path.parent.parent

    import yaml

    config = yaml.safe_load(config_path.read_text())
    root = (project_root / config["data"]["root"]).resolve()
    train_csv = root / config["data"]["train_csv"]

    df = pd.read_csv(train_csv)
    groups = df[config["data"]["group_col"]].values
    labels = df[config["data"]["label_col"]].values

    out_splits = project_root / "outputs" / "cv_splits_two_stream"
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
        train_path = out_splits / f"train_fold{fold_idx}.csv"
        val_path = out_splits / f"val_fold{fold_idx}.csv"
        train_df.to_csv(train_path, index=False)
        val_df.to_csv(val_path, index=False)

        run_name = f"cv_two_stream_fold{fold_idx}"
        cmd = [
            "python3",
            "-m",
            "src.train_two_stream",
            "--config",
            str(config_path),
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
