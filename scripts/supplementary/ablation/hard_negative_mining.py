from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create oversampled train CSV from hard errors.")
    parser.add_argument("--train_csv", type=str, required=True)
    parser.add_argument("--predictions", type=str, required=True, help="predictions_train.csv")
    parser.add_argument("--threshold_json", type=str, required=True)
    parser.add_argument("--out_csv", type=str, required=True)
    parser.add_argument("--repeat", type=int, default=2, help="How many extra times to repeat hard samples.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_df = pd.read_csv(args.train_csv)
    pred_df = pd.read_csv(args.predictions)

    if "PatientNumber" not in pred_df and "patient" in pred_df:
        pred_df["PatientNumber"] = pred_df["patient"]
    if "SliceNumber" not in pred_df and "slice" in pred_df:
        pred_df["SliceNumber"] = pred_df["slice"]
    if "label" not in pred_df and "Fracture_Yes_No" in pred_df:
        pred_df["label"] = pred_df["Fracture_Yes_No"]

    thr = json.loads(Path(args.threshold_json).read_text()).get("threshold", 0.5)
    pred_df["pred"] = (pred_df["prob"].values >= thr).astype(int)
    if "label" not in pred_df:
        raise KeyError("Missing label column in predictions")

    # Hard errors = FN or FP
    hard = pred_df[
        ((pred_df["label"] == 1) & (pred_df["pred"] == 0))
        | ((pred_df["label"] == 0) & (pred_df["pred"] == 1))
    ]
    if hard.empty:
        train_df.to_csv(args.out_csv, index=False)
        print("No hard errors found, wrote original train_csv")
        return

    hard_keys = hard[["PatientNumber", "SliceNumber"]].drop_duplicates()
    hard_rows = train_df.merge(hard_keys, on=["PatientNumber", "SliceNumber"], how="inner")

    extra = pd.concat([hard_rows] * args.repeat, ignore_index=True)
    out_df = pd.concat([train_df, extra], ignore_index=True)
    out_df.to_csv(args.out_csv, index=False)
    print(f"Wrote {args.out_csv} with {len(out_df)} rows (added {len(extra)} hard samples)")


if __name__ == "__main__":
    main()
