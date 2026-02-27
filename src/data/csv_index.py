from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

from .image_resolver import try_resolve_slice_path


@dataclass
class SplitFrames:
    train: pd.DataFrame
    val: pd.DataFrame


def load_split_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def group_train_val_split(
    df: pd.DataFrame,
    group_col: str,
    val_ratio: float,
    seed: int,
) -> SplitFrames:
    splitter = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
    groups = df[group_col].values
    train_idx, val_idx = next(splitter.split(df, groups=groups))
    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    return SplitFrames(train=train_df, val=val_df)


def group_train_val_split_stratified(
    df: pd.DataFrame,
    group_col: str,
    label_col: str,
    val_ratio: float,
    seed: int,
    min_pos: int = 1,
    min_neg: int = 1,
    max_tries: int = 200,
) -> SplitFrames:
    patient_df = (
        df.groupby(group_col)[label_col]
        .max()
        .reset_index()
        .rename(columns={label_col: "label"})
    )
    labels = patient_df["label"].astype(int).values
    for offset in range(max_tries):
        split_seed = seed + offset
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=split_seed)
        train_idx, val_idx = next(splitter.split(patient_df, labels))
        val_pat = patient_df.iloc[val_idx].reset_index(drop=True)
        counts = val_pat["label"].value_counts().to_dict()
        pos = int(counts.get(1, 0))
        neg = int(counts.get(0, 0))
        if pos >= min_pos and neg >= min_neg:
            train_pat_ids = set(patient_df.iloc[train_idx][group_col].tolist())
            val_pat_ids = set(val_pat[group_col].tolist())
            train_df = df[df[group_col].isin(train_pat_ids)].reset_index(drop=True)
            val_df = df[df[group_col].isin(val_pat_ids)].reset_index(drop=True)
            return SplitFrames(train=train_df, val=val_df)
    raise RuntimeError(
        f"Failed to find stratified val split with >= {min_pos} pos and >= {min_neg} neg "
        f"after {max_tries} tries."
    )


def warn_if_degenerate(df: pd.DataFrame, label_col: str) -> str | None:
    unique = df[label_col].unique().tolist()
    if len(unique) < 2:
        return f"Warning: validation split has single class {unique}. Consider adjusting split."
    return None


def filter_missing_samples(
    df: pd.DataFrame, image_root: str | Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing = []
    keep_idx = []
    for idx, row in df.iterrows():
        patient = int(row["PatientNumber"])
        slice_number = int(row["SliceNumber"])
        path = try_resolve_slice_path(image_root, patient, slice_number)
        if path is None:
            missing.append({"PatientNumber": patient, "SliceNumber": slice_number})
        else:
            keep_idx.append(idx)
    filtered = df.loc[keep_idx].reset_index(drop=True)
    missing_df = pd.DataFrame(missing)
    return filtered, missing_df
