from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from src.utils.metrics import compute_auc, compute_brier, compute_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Statistical significance tests and bootstrap CIs")
    parser.add_argument("--pred_a", type=str, required=True, help="Predictions CSV for model A")
    parser.add_argument("--pred_b", type=str, default=None, help="Predictions CSV for model B (optional)")
    parser.add_argument("--label_col", type=str, default="label")
    parser.add_argument("--prob_col", type=str, default="prob")
    parser.add_argument("--logit_col", type=str, default="logit")
    parser.add_argument("--patient_col", type=str, default="patient")
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--threshold_from", type=str, default=None, help="Val predictions to optimize threshold")
    parser.add_argument("--threshold_metric", type=str, default="f2", choices=["f1", "f2", "accuracy"])
    parser.add_argument("--threshold_patient", action="store_true", help="Optimize threshold on patient-level aggregates")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument(
        "--bootstrap_by",
        type=str,
        default="patient",
        choices=["patient", "sample", "patient_cluster"],
        help="patient: aggregate first; sample: iid; patient_cluster: sample patients, keep all slices",
    )
    parser.add_argument("--patient_agg", type=str, default="max", choices=["max", "mean"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="outputs/stat_tests.json")
    return parser.parse_args()


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _has_both_classes(y: np.ndarray) -> bool:
    y = np.asarray(y)
    y = y[np.isfinite(y)]
    if y.size == 0:
        return False
    return np.unique(y.astype(int)).size >= 2


def _normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _wilcoxon_signed_rank(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    mask = np.isfinite(x) & np.isfinite(y)
    d = (x - y)[mask]
    d = d[d != 0]
    n = d.size
    if n == 0:
        return 0.0, 1.0
    ranks = np.argsort(np.argsort(np.abs(d))) + 1
    w_pos = float(np.sum(ranks[d > 0]))
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0
    z = (w_pos - mean_w) / math.sqrt(var_w + 1e-12)
    p = 2.0 * (1.0 - _normal_cdf(abs(z)))
    return z, p


def _mcnemar(b: int, c: int) -> float:
    # continuity-corrected McNemar test (df=1)
    if b + c == 0:
        return 1.0
    chi2 = (abs(b - c) - 1.0) ** 2 / (b + c)
    # p-value for chi-square with df=1
    p = math.erfc(math.sqrt(chi2 / 2.0))
    return p


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    sorted_x = np.sort(x)
    n = len(x)
    midranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        mid = 0.5 * (i + j - 1) + 1
        midranks[i:j] = mid
        i = j
    # map back
    ranks = np.empty(n, dtype=float)
    ranks[np.argsort(x)] = midranks
    return ranks


def _fast_delong(preds: np.ndarray, label_1_count: int) -> Tuple[np.ndarray, np.ndarray]:
    m = label_1_count
    n = preds.shape[1] - m
    pos = preds[:, :m]
    neg = preds[:, m:]
    k = preds.shape[0]
    tx = np.empty((k, m))
    ty = np.empty((k, n))
    for r in range(k):
        tx[r] = _compute_midrank(pos[r])
        ty[r] = _compute_midrank(neg[r])
    tz = np.empty((k, m + n))
    for r in range(k):
        tz[r] = _compute_midrank(preds[r])
    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1) / 2.0) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    return aucs, sx / m + sy / n


def delong_roc_test(y_true: np.ndarray, y_score_a: np.ndarray, y_score_b: np.ndarray) -> Dict[str, float]:
    y_true = y_true.astype(int)
    order = np.argsort(-y_score_a)
    y_true = y_true[order]
    y_score_a = y_score_a[order]
    y_score_b = y_score_b[order]
    label_1_count = int(y_true.sum())
    preds = np.vstack([y_score_a, y_score_b])
    aucs, cov = _fast_delong(preds, label_1_count)
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = diff / math.sqrt(var + 1e-12)
    p = 2 * (1 - _normal_cdf(abs(z)))
    return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "z": float(z), "p": float(p)}


def _resolve_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _standardize_df(
    df: pd.DataFrame,
    label_col: str,
    prob_col: str,
    logit_col: str,
    patient_col: str,
) -> pd.DataFrame:
    label_key = _resolve_column(df, [label_col, "label", "Label", "Fracture_Yes_No"])
    prob_key = _resolve_column(df, [prob_col, "prob", "Probability"])
    logit_key = _resolve_column(df, [logit_col, "logit", "Logit"])
    patient_key = _resolve_column(df, [patient_col, "PatientNumber", "patient", "PatientID", "subject_id"])
    slice_key = _resolve_column(df, ["SliceNumber", "slice", "Slice"])

    if prob_key is None and logit_key is not None:
        df["prob"] = _sigmoid(df[logit_key].values.astype(float))
        prob_key = "prob"

    rename_map = {}
    if label_key is not None and label_key != "label":
        rename_map[label_key] = "label"
    if prob_key is not None and prob_key != "prob":
        rename_map[prob_key] = "prob"
    if patient_key is not None and patient_key != "patient":
        rename_map[patient_key] = "patient"
    if slice_key is not None and slice_key != "slice":
        rename_map[slice_key] = "slice"
    if rename_map:
        df = df.rename(columns=rename_map)

    return df


def _load_preds(path: str, label_col: str, prob_col: str, logit_col: str, patient_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = _standardize_df(df, label_col, prob_col, logit_col, patient_col)
    if "prob" not in df.columns and "logit" in df.columns:
        df["prob"] = _sigmoid(df["logit"].values.astype(float))
    return df


def _aggregate_patient(df: pd.DataFrame, patient_col: str, prob_col: str, label_col: str, agg: str) -> pd.DataFrame:
    rows = []
    for pid, g in df.groupby(patient_col):
        if agg == "mean":
            prob = float(g[prob_col].mean())
        else:
            prob = float(g[prob_col].max())
        label = float(g[label_col].max())
        rows.append({patient_col: pid, "prob": prob, "label": label})
    return pd.DataFrame(rows)


def _select_threshold(df: pd.DataFrame, metric: str) -> float:
    best = {"thr": 0.5, "score": -1.0}
    for thr in np.arange(0.05, 0.96, 0.01):
        m = compute_metrics(df["label"].values, df["prob"].values, thr)
        score = m.get(metric, 0.0)
        if score > best["score"]:
            best = {"thr": float(thr), "score": float(score)}
    return float(best["thr"])


def _bootstrap_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, n: int, rng: np.random.RandomState) -> Dict[str, np.ndarray]:
    metrics = {"accuracy": [], "precision": [], "recall": [], "specificity": [], "f1": [], "f2": [], "roc_auc": [], "pr_auc": [], "brier": []}
    idxs = np.arange(y_true.size)
    for _ in range(n):
        sample_idx = rng.choice(idxs, size=idxs.size, replace=True)
        yt = y_true[sample_idx]
        yp = y_prob[sample_idx]
        m = compute_metrics(yt, yp, threshold)
        metrics["accuracy"].append(m["accuracy"])
        metrics["precision"].append(m["precision"])
        metrics["recall"].append(m["recall"])
        metrics["specificity"].append(m["specificity"])
        metrics["f1"].append(m["f1"])
        metrics["f2"].append(m["f2"])
        if _has_both_classes(yt):
            aucs = compute_auc(yt, yp)
            metrics["roc_auc"].append(aucs.get("roc_auc", float("nan")))
            metrics["pr_auc"].append(aucs.get("pr_auc", float("nan")))
        else:
            metrics["roc_auc"].append(float("nan"))
            metrics["pr_auc"].append(float("nan"))
        metrics["brier"].append(compute_brier(yt, yp))
    return {k: np.array(v, dtype=float) for k, v in metrics.items()}


def _bootstrap_metrics_with_indices(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    indices_list: list[np.ndarray],
) -> Dict[str, np.ndarray]:
    metrics = {"accuracy": [], "precision": [], "recall": [], "specificity": [], "f1": [], "f2": [], "roc_auc": [], "pr_auc": [], "brier": []}
    for idx in indices_list:
        yt = y_true[idx]
        yp = y_prob[idx]
        m = compute_metrics(yt, yp, threshold)
        metrics["accuracy"].append(m["accuracy"])
        metrics["precision"].append(m["precision"])
        metrics["recall"].append(m["recall"])
        metrics["specificity"].append(m["specificity"])
        metrics["f1"].append(m["f1"])
        metrics["f2"].append(m["f2"])
        if _has_both_classes(yt):
            aucs = compute_auc(yt, yp)
            metrics["roc_auc"].append(aucs.get("roc_auc", float("nan")))
            metrics["pr_auc"].append(aucs.get("pr_auc", float("nan")))
        else:
            metrics["roc_auc"].append(float("nan"))
            metrics["pr_auc"].append(float("nan"))
        metrics["brier"].append(compute_brier(yt, yp))
    return {k: np.array(v, dtype=float) for k, v in metrics.items()}


def _cluster_bootstrap_indices(patient_ids: np.ndarray, n: int, rng: np.random.RandomState) -> list[np.ndarray]:
    patient_ids = np.asarray(patient_ids)
    unique_ids = np.unique(patient_ids)
    indices_list = []
    for _ in range(n):
        sampled = rng.choice(unique_ids, size=unique_ids.size, replace=True)
        idx = np.concatenate([np.where(patient_ids == pid)[0] for pid in sampled])
        indices_list.append(idx)
    return indices_list


def _ci_from_samples(samples: np.ndarray, alpha: float = 0.05) -> Tuple[float, float]:
    samples = samples[~np.isnan(samples)]
    if samples.size == 0:
        return float("nan"), float("nan")
    low = np.percentile(samples, 100 * (alpha / 2.0))
    high = np.percentile(samples, 100 * (1 - alpha / 2.0))
    return float(low), float(high)


def main() -> None:
    args = parse_args()
    rng = np.random.RandomState(args.seed)

    df_a = _load_preds(args.pred_a, args.label_col, args.prob_col, args.logit_col, args.patient_col)
    df_b = _load_preds(args.pred_b, args.label_col, args.prob_col, args.logit_col, args.patient_col) if args.pred_b else None

    # Determine threshold
    if args.threshold is not None:
        threshold = float(args.threshold)
    elif args.threshold_from:
        df_thr = _load_preds(args.threshold_from, args.label_col, args.prob_col, args.logit_col, args.patient_col)
        if args.threshold_patient:
            agg_thr = _aggregate_patient(df_thr, args.patient_col, args.prob_col, args.label_col, args.patient_agg)
            threshold = _select_threshold(agg_thr, args.threshold_metric)
        else:
            threshold = _select_threshold(df_thr.rename(columns={args.label_col: "label", args.prob_col: "prob"}), args.threshold_metric)
    else:
        threshold = _select_threshold(df_a.rename(columns={args.label_col: "label", args.prob_col: "prob"}), args.threshold_metric)

    # Aggregate if patient-level
    patient_ids = None
    if args.bootstrap_by == "patient":
        agg_a = _aggregate_patient(df_a, "patient", "prob", "label", args.patient_agg)
        if df_b is not None:
            agg_b = _aggregate_patient(df_b, "patient", "prob", "label", args.patient_agg)
            merged = agg_a.merge(agg_b, on="patient", suffixes=("_a", "_b"))
            y_true_a = merged["label_a"].values.astype(float)
            y_prob_a = merged["prob_a"].values.astype(float)
            y_true_b = merged["label_b"].values.astype(float)
            y_prob_b = merged["prob_b"].values.astype(float)
        else:
            y_true_a = agg_a["label"].values.astype(float)
            y_prob_a = agg_a["prob"].values.astype(float)
    else:
        join_cols = ["patient"]
        if "slice" in df_a.columns and df_b is not None and "slice" in df_b.columns:
            join_cols.append("slice")
        if df_b is not None:
            merged = df_a.merge(df_b, on=join_cols, suffixes=("_a", "_b"))
            patient_ids = merged["patient"].values
            y_true_a = merged["label_a"].values.astype(float)
            y_prob_a = merged["prob_a"].values.astype(float)
            y_true_b = merged["label_b"].values.astype(float)
            y_prob_b = merged["prob_b"].values.astype(float)
        else:
            patient_ids = df_a["patient"].values
            y_true_a = df_a["label"].values.astype(float)
            y_prob_a = df_a["prob"].values.astype(float)

    results: Dict[str, object] = {"threshold": threshold}

    # Model A metrics and bootstrap CI
    metrics_a = compute_metrics(y_true_a, y_prob_a, threshold)
    metrics_a["brier"] = compute_brier(y_true_a, y_prob_a)
    if _has_both_classes(y_true_a):
        metrics_a.update(compute_auc(y_true_a, y_prob_a))
    else:
        metrics_a.update({"roc_auc": float("nan"), "pr_auc": float("nan")})
    cluster_indices = None
    if args.bootstrap_by == "patient_cluster":
        if patient_ids is None:
            raise ValueError("patient_cluster requires patient ids (slice-level data).")
        cluster_indices = _cluster_bootstrap_indices(patient_ids, args.bootstrap, rng)
        boot_a = _bootstrap_metrics_with_indices(y_true_a, y_prob_a, threshold, cluster_indices)
    else:
        boot_a = _bootstrap_metrics(y_true_a, y_prob_a, threshold, args.bootstrap, rng)
    ci_a = {k: _ci_from_samples(v) for k, v in boot_a.items()}
    results["model_a"] = {"metrics": metrics_a, "ci": ci_a}

    if args.pred_b:
        metrics_b = compute_metrics(y_true_b, y_prob_b, threshold)
        metrics_b["brier"] = compute_brier(y_true_b, y_prob_b)
        if _has_both_classes(y_true_b):
            metrics_b.update(compute_auc(y_true_b, y_prob_b))
        else:
            metrics_b.update({"roc_auc": float("nan"), "pr_auc": float("nan")})
        if args.bootstrap_by == "patient_cluster":
            if cluster_indices is None:
                raise ValueError("patient_cluster requires patient ids (slice-level data).")
            boot_b = _bootstrap_metrics_with_indices(y_true_b, y_prob_b, threshold, cluster_indices)
        else:
            boot_b = _bootstrap_metrics(y_true_b, y_prob_b, threshold, args.bootstrap, rng)
        ci_b = {k: _ci_from_samples(v) for k, v in boot_b.items()}
        results["model_b"] = {"metrics": metrics_b, "ci": ci_b}

        # DeLong test for ROC-AUC
        if _has_both_classes(y_true_a) and _has_both_classes(y_true_b):
            results["delong_roc_auc"] = delong_roc_test(y_true_a, y_prob_a, y_prob_b)
        else:
            results["delong_roc_auc"] = {"auc_a": float("nan"), "auc_b": float("nan"), "z": float("nan"), "p": 1.0}

        # Wilcoxon on bootstrap PR-AUC distributions
        z, p = _wilcoxon_signed_rank(boot_a["pr_auc"], boot_b["pr_auc"])
        results["wilcoxon_pr_auc"] = {"z": float(z), "p": float(p)}

        # McNemar for sensitivity/specificity
        y_pred_a = (y_prob_a >= threshold).astype(int)
        y_pred_b = (y_prob_b >= threshold).astype(int)
        # Sensitivity: positives only
        pos_mask = y_true_a.astype(int) == 1
        b = int(((y_pred_a == 1) & (y_pred_b == 0) & pos_mask).sum())
        c = int(((y_pred_a == 0) & (y_pred_b == 1) & pos_mask).sum())
        results["mcnemar_sensitivity_p"] = float(_mcnemar(b, c))
        # Specificity: negatives only
        neg_mask = y_true_a.astype(int) == 0
        b = int(((y_pred_a == 0) & (y_pred_b == 1) & neg_mask).sum())
        c = int(((y_pred_a == 1) & (y_pred_b == 0) & neg_mask).sum())
        results["mcnemar_specificity_p"] = float(_mcnemar(b, c))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved statistical test results to {out_path}")


if __name__ == "__main__":
    main()
