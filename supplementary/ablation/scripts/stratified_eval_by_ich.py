from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.utils.metrics import compute_auc, compute_metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stratified fracture classification evaluation by ICH presence (requires ICH presence labels)."
    )
    parser.add_argument("--pred_csv", type=str, required=True, help="predictions_{split}.csv with PatientNumber, SliceNumber, label, prob.")
    parser.add_argument("--ich_csv", type=str, required=True, help="CSV with PatientNumber, SliceNumber, ich_present (0/1).")
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--out_prefix", type=str, required=True, help="Output prefix (without extension).")
    args = parser.parse_args()

    pred = pd.read_csv(args.pred_csv)
    ich = pd.read_csv(args.ich_csv)
    for col in ["PatientNumber", "SliceNumber", "label", "prob"]:
        if col not in pred.columns:
            raise ValueError(f"pred_csv missing required column: {col}")
    for col in ["PatientNumber", "SliceNumber", "ich_present"]:
        if col not in ich.columns:
            raise ValueError(f"ich_csv missing required column: {col}")

    df = pred.merge(ich, on=["PatientNumber", "SliceNumber"], how="left")
    if df["ich_present"].isna().any():
        missing = int(df["ich_present"].isna().sum())
        print(f"Warning: {missing} rows missing ich_present; dropping them for stratified metrics.")
        df = df.dropna(subset=["ich_present"]).copy()

    df["ich_present"] = df["ich_present"].astype(int)
    thr = float(args.threshold)
    y = df["label"].values.astype(float)
    p = df["prob"].values.astype(float)
    y_pred = (p >= thr).astype(int)

    out: Dict[str, Any] = {
        "threshold": thr,
        "n_rows": int(len(df)),
        "overall": {**compute_metrics(y, p, thr), **compute_auc(y, p)},
        "by_ich_present": {},
        "conditional": {},
    }

    rows = []
    for ich_val in [0, 1]:
        sub = df[df["ich_present"] == ich_val].copy()
        ys = sub["label"].values.astype(float)
        ps = sub["prob"].values.astype(float)
        metrics = compute_metrics(ys, ps, thr)
        metrics.update(compute_auc(ys, ps))
        out["by_ich_present"][str(ich_val)] = {
            "n": int(len(sub)),
            "n_pos": int((ys == 1).sum()),
            "n_neg": int((ys == 0).sum()),
            **metrics,
        }
        rows.append(
            {
                "ich_present": ich_val,
                "n": int(len(sub)),
                "n_pos": int((ys == 1).sum()),
                "n_neg": int((ys == 0).sum()),
                "sensitivity": float(metrics["recall"]),
                "specificity": float(metrics["specificity"]),
                "precision": float(metrics["precision"]),
                "f2": float(metrics["f2"]),
                "roc_auc": float(metrics.get("roc_auc", float("nan"))),
                "pr_auc": float(metrics.get("pr_auc", float("nan"))),
            }
        )

    # Conditional breakdown requested by reviewers:
    # - Recall on true fracture-positive slices, split by ich_present.
    # - False positive rate on true fracture-negative slices, split by ich_present.
    df["pred"] = y_pred
    pos = df[df["label"] == 1]
    neg = df[df["label"] == 0]

    def rate(sub: pd.DataFrame, numerator_col: str) -> float:
        if len(sub) == 0:
            return float("nan")
        return float(sub[numerator_col].mean())

    # Recall = P(pred=1 | label=1)
    pos = pos.copy()
    pos["is_tp"] = pos["pred"] == 1
    out["conditional"]["recall_given_pos_by_ich"] = {
        "ich0": rate(pos[pos["ich_present"] == 0], "is_tp"),
        "ich1": rate(pos[pos["ich_present"] == 1], "is_tp"),
        "n_pos_ich0": int((pos["ich_present"] == 0).sum()),
        "n_pos_ich1": int((pos["ich_present"] == 1).sum()),
    }

    # FPR = P(pred=1 | label=0)
    neg = neg.copy()
    neg["is_fp"] = neg["pred"] == 1
    out["conditional"]["fpr_given_neg_by_ich"] = {
        "ich0": rate(neg[neg["ich_present"] == 0], "is_fp"),
        "ich1": rate(neg[neg["ich_present"] == 1], "is_fp"),
        "n_neg_ich0": int((neg["ich_present"] == 0).sum()),
        "n_neg_ich1": int((neg["ich_present"] == 1).sum()),
    }

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    (out_prefix.with_suffix(".json")).write_text(json.dumps(out, indent=2))
    pd.DataFrame(rows).to_csv(out_prefix.with_suffix(".csv"), index=False)
    print(f"Wrote {out_prefix.with_suffix('.json')} and {out_prefix.with_suffix('.csv')}")


if __name__ == "__main__":
    main()

