from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.csv_index import filter_missing_samples


def _try_split(
    patient_df: pd.DataFrame,
    test_size: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    labels = patient_df["label"].values
    for train_idx, test_idx in splitter.split(patient_df, labels):
        train_pat = patient_df.iloc[train_idx].reset_index(drop=True)
        test_pat = patient_df.iloc[test_idx].reset_index(drop=True)
        return train_pat, test_pat
    raise RuntimeError("Failed to generate split.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create patient-level stratified train/test split")
    parser.add_argument("--input", type=str, required=True, help="Input CSV (all slices)")
    parser.add_argument("--label_col", type=str, default="Fracture_Yes_No")
    parser.add_argument("--patient_col", type=str, default="PatientNumber")
    parser.add_argument("--root", type=str, default="..", help="Root path for dataset dirs")
    parser.add_argument(
        "--dataset_dirs",
        type=str,
        default="",
        help="Comma-separated dataset dirs to validate after filtering (e.g., dataset_windowing_img_overall,...)",
    )
    parser.add_argument(
        "--test_from_train",
        action="store_true",
        help="Validate test split against train folder instead of test folder",
    )
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min_pos_test", type=int, default=3)
    parser.add_argument("--min_neg_test", type=int, default=3)
    parser.add_argument("--max_tries", type=int, default=200)
    parser.add_argument("--out_train", type=str, required=True)
    parser.add_argument("--out_test", type=str, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input)
    dataset_dirs = [d.strip() for d in args.dataset_dirs.split(",") if d.strip()]
    root = Path(args.root)

    patient_df = (
        df.groupby(args.patient_col)[args.label_col]
        .max()
        .reset_index()
        .rename(columns={args.label_col: "label"})
    )

    train_pat = test_pat = None
    for offset in range(args.max_tries):
        seed = args.seed + offset
        train_pat, test_pat = _try_split(patient_df, args.test_size, seed)
        test_counts = test_pat["label"].value_counts().to_dict()
        pos = int(test_counts.get(1, 0))
        neg = int(test_counts.get(0, 0))
        if pos < args.min_pos_test or neg < args.min_neg_test:
            continue

        train_pat_ids = set(train_pat[args.patient_col].tolist())
        test_pat_ids = set(test_pat[args.patient_col].tolist())
        train_rows = df[df[args.patient_col].isin(train_pat_ids)].reset_index(drop=True)
        test_rows = df[df[args.patient_col].isin(test_pat_ids)].reset_index(drop=True)

        valid_after_filter = True
        if dataset_dirs:
            for d in dataset_dirs:
                split_root = "train" if args.test_from_train else "test"
                test_filtered, _ = filter_missing_samples(test_rows, root / d / split_root)
                counts = (
                    test_filtered.groupby(args.patient_col)[args.label_col]
                    .max()
                    .value_counts()
                    .to_dict()
                )
                pos_f = int(counts.get(1, 0))
                neg_f = int(counts.get(0, 0))
                if pos_f < args.min_pos_test or neg_f < args.min_neg_test:
                    valid_after_filter = False
                    break
        if valid_after_filter:
            print(f"Using seed {seed} | test pos={pos} neg={neg}")
            break
    else:
        raise RuntimeError(
            f"Failed to find valid split with >= {args.min_pos_test} pos "
            f"and >= {args.min_neg_test} neg in test after {args.max_tries} tries."
        )

    train_pat_ids = set(train_pat[args.patient_col].tolist())
    test_pat_ids = set(test_pat[args.patient_col].tolist())

    train_rows = df[df[args.patient_col].isin(train_pat_ids)].reset_index(drop=True)
    test_rows = df[df[args.patient_col].isin(test_pat_ids)].reset_index(drop=True)

    Path(args.out_train).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_test).parent.mkdir(parents=True, exist_ok=True)
    train_rows.to_csv(args.out_train, index=False)
    test_rows.to_csv(args.out_test, index=False)

    print(f"Wrote train split: {args.out_train} (rows={len(train_rows)})")
    print(f"Wrote test split: {args.out_test} (rows={len(test_rows)})")
    print("Patient counts (train/test):")
    print(train_rows.groupby(args.patient_col)[args.label_col].max().value_counts().to_dict())
    print(test_rows.groupby(args.patient_col)[args.label_col].max().value_counts().to_dict())


if __name__ == "__main__":
    main()
