from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np

try:
    from sklearn.metrics import average_precision_score, roc_auc_score
except ImportError:  # pragma: no cover
    average_precision_score = None
    roc_auc_score = None


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    # Numerically stable sigmoid
    pos_mask = x >= 0
    neg_mask = ~pos_mask
    out = np.empty_like(x, dtype=np.float32)
    out[pos_mask] = 1.0 / (1.0 + np.exp(-x[pos_mask]))
    exp_x = np.exp(x[neg_mask])
    out[neg_mask] = exp_x / (1.0 + exp_x)
    return out


def _safe_div(numer: float, denom: float) -> float:
    return float(numer / denom) if denom > 0 else 0.0


def confusion_from_probs(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> Tuple[int, int, int, int]:
    y_pred = (y_prob >= threshold).astype(int)
    y_true = y_true.astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    return tn, fp, fn, tp


def fbeta(precision: float, recall: float, beta: float) -> float:
    if precision == 0.0 and recall == 0.0:
        return 0.0
    beta2 = beta * beta
    return (1 + beta2) * precision * recall / (beta2 * precision + recall + 1e-12)


def compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> Dict[str, float | int]:
    tn, fp, fn, tp = confusion_from_probs(y_true, y_prob, threshold)
    accuracy = _safe_div(tp + tn, tp + tn + fp + fn)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    balanced_accuracy = (recall + specificity) / 2.0
    npv = _safe_div(tn, tn + fn)
    f1 = fbeta(precision, recall, beta=1.0)
    f2 = fbeta(precision, recall, beta=2.0)
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "sensitivity": recall,
        "specificity": specificity,
        "balanced_accuracy": balanced_accuracy,
        "npv": npv,
        "f1": f1,
        "f2": f2,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def compute_brier(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return float(np.mean((y_prob - y_true) ** 2))


def compute_auc(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    results: Dict[str, float] = {}
    unique = np.unique(y_true.astype(int))
    if unique.size < 2:
        # Avoid UndefinedMetricWarning when only one class present
        results["roc_auc"] = float("nan")
        results["pr_auc"] = float("nan")
        return results
    if roc_auc_score is not None:
        try:
            results["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            results["roc_auc"] = float("nan")
    if average_precision_score is not None:
        try:
            results["pr_auc"] = float(average_precision_score(y_true, y_prob))
        except ValueError:
            results["pr_auc"] = float("nan")
    return results


def sweep_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Iterable[float],
) -> Dict[str, float]:
    best = {"threshold": 0.5, "f2": -1.0, "f1": 0.0, "accuracy": 0.0}
    for thr in thresholds:
        metrics = compute_metrics(y_true, y_prob, thr)
        if metrics["f2"] > best["f2"]:
            best = {
                "threshold": float(thr),
                "f2": float(metrics["f2"]),
                "f1": float(metrics["f1"]),
                "accuracy": float(metrics["accuracy"]),
            }
    return best


def aggregate_by_patient(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_ids: np.ndarray,
    agg: str = "max",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    unique_ids = np.array(sorted(set(patient_ids.tolist())))
    patient_true = []
    patient_prob = []
    for pid in unique_ids:
        mask = patient_ids == pid
        t = y_true[mask]
        p = y_prob[mask]
        if t.size == 0:
            continue
        if agg == "mean":
            p_agg = float(np.mean(p))
        else:
            p_agg = float(np.max(p))
        t_agg = float(np.max(t))
        patient_true.append(t_agg)
        patient_prob.append(p_agg)
    return np.array(patient_true), np.array(patient_prob), unique_ids
