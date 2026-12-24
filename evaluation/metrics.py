"""Multi-label metrics computed from probabilities (sigmoid of logits).

Threshold-free: per-finding ROC-AUC and Average Precision, plus their macro means.
Threshold-based (per finding): precision, recall (sensitivity), specificity, F1 and
the confusion matrix, plus macro means and micro-averaged precision/recall/F1.
Thresholds are tuned on the validation split only (``tune_thresholds``).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from data.dataset import LABELS

MACRO_KEYS = ("auroc", "ap", "precision", "recall", "specificity", "f1")


def safe_auroc(y: np.ndarray, p: np.ndarray) -> float:
    """ROC-AUC, or NaN when only one class is present (AUC is undefined)."""
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def safe_ap(y: np.ndarray, p: np.ndarray) -> float:
    return float(average_precision_score(y, p)) if y.sum() > 0 else float("nan")


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den else 0.0


def threshold_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = p >= threshold
    pos = y == 1
    tp, fp = int((pred & pos).sum()), int((pred & ~pos).sum())
    fn, tn = int((~pred & pos).sum()), int((~pred & ~pos).sum())
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    return {
        "threshold": float(threshold),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision,
        "recall": recall,
        "specificity": _ratio(tn, tn + fp),
        "f1": _ratio(2 * precision * recall, precision + recall),
        "accuracy": _ratio(tp + tn, len(y)),
    }


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, thresholds: Sequence[float] | float = 0.5,
                    labels: Sequence[str] = LABELS) -> dict:
    """Metrics for [N, K] 0/1 targets and [N, K] probabilities."""
    y_true = np.asarray(y_true).astype(np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    k = len(labels)
    thr = np.full(k, float(thresholds)) if np.isscalar(thresholds) else np.asarray(thresholds, dtype=np.float64)

    per_label = {}
    for j, name in enumerate(labels):
        y, p = y_true[:, j], y_prob[:, j]
        per_label[name] = {
            "n": int(len(y)),
            "positives": int(y.sum()),
            "prevalence": float(y.mean()) if len(y) else float("nan"),
            "auroc": safe_auroc(y, p),
            "ap": safe_ap(y, p),
            **threshold_metrics(y, p, thr[j]),
        }
    macro = {key: float(np.nanmean([per_label[n][key] for n in labels])) for key in MACRO_KEYS}
    tp = sum(per_label[n]["tp"] for n in labels)
    fp = sum(per_label[n]["fp"] for n in labels)
    fn = sum(per_label[n]["fn"] for n in labels)
    micro_p, micro_r = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    micro = {"precision": micro_p, "recall": micro_r, "f1": _ratio(2 * micro_p * micro_r, micro_p + micro_r)}
    return {"per_label": per_label, "macro": macro, "micro": micro}


def metrics_table(metrics: dict) -> pd.DataFrame:
    """One row per finding plus a ``macro`` row, for CSV export."""
    rows = [{"finding": name, **values} for name, values in metrics["per_label"].items()]
    rows.append({"finding": "macro", **metrics["macro"]})
    return pd.DataFrame(rows)


def tune_thresholds(y_true: np.ndarray, y_prob: np.ndarray, method: str = "f1") -> np.ndarray:
    """Per-finding decision thresholds. Call with VALIDATION predictions only.

    ``f1``: threshold maximising F1. ``youden``: threshold maximising TPR - FPR.
    """
    y_true = np.asarray(y_true).astype(np.int64)
    out = np.full(y_true.shape[1], 0.5)
    for j in range(y_true.shape[1]):
        y, p = y_true[:, j], np.asarray(y_prob[:, j], dtype=np.float64)
        if not 0 < y.sum() < len(y):
            continue  # undefined without both classes; keep 0.5
        if method == "f1":
            precision, recall, thr = precision_recall_curve(y, p)
            f1 = np.divide(2 * precision * recall, precision + recall,
                           out=np.zeros_like(precision), where=(precision + recall) > 0)
            out[j] = thr[int(np.argmax(f1[:-1]))]  # the last PR point has no threshold
        elif method == "youden":
            fpr, tpr, thr = roc_curve(y, p)
            j_stat = tpr[1:] - fpr[1:]  # the first ROC threshold is +inf
            out[j] = thr[1:][int(np.argmax(j_stat))]
        else:
            raise ValueError(f"threshold method must be 'f1' or 'youden', got {method!r}")
    return out


def bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, groups: Sequence, n_boot: int = 1000,
                 seed: int = 0, labels: Sequence[str] = LABELS, alpha: float = 0.05) -> dict:
    """Percentile CIs for per-finding and macro AUROC/AP, resampling PATIENTS with replacement.

    Images of one patient are correlated, so resampling patients (not images)
    gives honest intervals.
    """
    y_true = np.asarray(y_true).astype(np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    _, group_index = np.unique(np.asarray(groups, dtype=str), return_inverse=True)
    order = np.argsort(group_index, kind="stable")
    bounds = np.cumsum(np.bincount(group_index))[:-1]
    members = np.split(order, bounds)
    rng = np.random.default_rng(seed)

    samples: dict[str, list[float]] = {f"{n}/{m}": [] for n in labels for m in ("auroc", "ap")}
    samples.update({"macro/auroc": [], "macro/ap": []})
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        aurocs, aps = [], []
        for j, name in enumerate(labels):
            y, p = y_true[idx, j], y_prob[idx, j]
            aurocs.append(safe_auroc(y, p))
            aps.append(safe_ap(y, p))
            samples[f"{name}/auroc"].append(aurocs[-1])
            samples[f"{name}/ap"].append(aps[-1])
        samples["macro/auroc"].append(float(np.nanmean(aurocs)))
        samples["macro/ap"].append(float(np.nanmean(aps)))

    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {key: {"low": float(np.nanpercentile(v, lo)), "high": float(np.nanpercentile(v, hi))}
            for key, v in samples.items()} | {"n_boot": n_boot, "n_patients": len(members), "level": 1 - alpha}
