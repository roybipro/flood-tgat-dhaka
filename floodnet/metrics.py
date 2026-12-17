import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def _safe(fn, y, s):
    return float(fn(y, s)) if 0 < y.sum() < len(y) else float("nan")


def evaluate(y, score, state, thr=None):
    """Overall metrics plus the two subsets where persistence cannot help:
    onset (currently dry segments: will they flood?) and recession (currently flooded: will they reopen?)."""
    y = np.asarray(y)
    out = {"n": int(len(y)), "pos_rate": float(y.mean()),
           "auroc": _safe(roc_auc_score, y, score), "ap": _safe(average_precision_score, y, score)}
    dry = state == 0
    out["onset_n_pos"] = int(y[dry].sum())
    out["onset_ap"] = _safe(average_precision_score, y[dry], score[dry])
    out["onset_auroc"] = _safe(roc_auc_score, y[dry], score[dry])
    wet = ~dry
    out["recession_auroc"] = _safe(roc_auc_score, 1 - y[wet], -score[wet]) if wet.any() else float("nan")
    if thr is not None:
        out["f1"] = float(f1_score(y, score >= thr, zero_division=0))
        out["thr"] = float(thr)
    return out


def best_threshold(y, score, default=0.5):
    """F1-optimal threshold on validation; falls back to `default` when validation has no positives
    (otherwise every candidate gives F1 = 0 and the lowest one would close every segment)."""
    y = np.asarray(y)
    if y.sum() == 0 or y.sum() == len(y):
        return float(default)
    qs = np.unique(np.quantile(score, np.linspace(0.5, 0.9995, 200)))
    f1 = np.array([f1_score(y, score >= q, zero_division=0) for q in qs])
    if not len(qs) or f1.max() == 0:
        return float(default)
    return float(qs[int(np.argmax(f1))])
