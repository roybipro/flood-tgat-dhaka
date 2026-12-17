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


def best_threshold(y, score):
    qs = np.unique(np.quantile(score, np.linspace(0.5, 0.999, 120)))
    f1 = [f1_score(y, score >= q, zero_division=0) for q in qs]
    return float(qs[int(np.argmax(f1))]) if len(qs) else 0.5
