"""Evaluation metrics.

Primary metric: **macro-F1** (each Bloom level counts equally). Because the
levels are ordinal we also report quadratic-weighted kappa (QWK) and mean
absolute level error (MAE). Because 96% of items follow the slot template we
report the *non-canonical subset* (items whose label differs from the slot's
default level) separately - that subset is where a model has to understand the
question rather than memorise the template.

Uncertainty: 95% CIs by **cluster bootstrap over creative questions** (the
four sub-questions of a stimulus are not independent).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score, log_loss, matthews_corrcoef,
                             precision_recall_fscore_support)

from utils.constants import LABELS, SLOT_CANONICAL_LABEL, LABEL2ID

K = len(LABELS)


def ece_score(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 15) -> float:
    conf = proba.max(1)
    pred = proba.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y_true[m]).mean() - conf[m].mean())
    return float(ece)


def core_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=range(K), zero_division=0)),
    }


def compute_metrics(y_true, y_pred, proba=None, slots=None) -> dict:
    y, p = np.asarray(y_true), np.asarray(y_pred)
    prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=range(K), zero_division=0)
    m = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=range(K), zero_division=0)),
        "weighted_f1": float(f1_score(y, p, average="weighted", labels=range(K), zero_division=0)),
        "macro_precision": float(prec.mean()),
        "macro_recall": float(rec.mean()),
        "mcc": float(matthews_corrcoef(y, p)) if len(set(y)) > 1 else 0.0,
        "cohen_kappa": float(cohen_kappa_score(y, p)) if len(set(y)) > 1 else 0.0,
        "qwk": float(cohen_kappa_score(y, p, weights="quadratic")) if len(set(y)) > 1 else 0.0,
        "mae_level": float(np.abs(y - p).mean()),
        "per_class": {LABELS[i]: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]),
                                  "support": int(sup[i])} for i in range(K)},
    }
    if proba is not None:
        pr = np.clip(np.asarray(proba, dtype=float), 1e-9, 1)
        pr = pr / pr.sum(1, keepdims=True)
        m["log_loss"] = float(log_loss(y, pr, labels=range(K)))
        m["ece"] = ece_score(y, pr)
    if slots is not None:
        canon = np.array([LABEL2ID[SLOT_CANONICAL_LABEL[s]] for s in slots])
        nc = y != canon
        m["n_noncanonical"] = int(nc.sum())
        if nc.any():
            m["noncanonical_accuracy"] = float((p[nc] == y[nc]).mean())
            m["noncanonical_macro_f1"] = float(f1_score(y[nc], p[nc], average="macro", labels=sorted(set(y[nc])), zero_division=0))
        m["canonical_accuracy"] = float((p[~nc] == y[~nc]).mean()) if (~nc).any() else float("nan")
        # how often the model departs from the template, and how often it is right when it does
        dep = p != canon
        m["pred_departure_rate"] = float(dep.mean())
        m["departure_precision"] = float((p[dep] == y[dep]).mean()) if dep.any() else float("nan")
    return m


def cluster_bootstrap_ci(y, p, groups, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """95% CI of accuracy and macro-F1 resampling whole creative questions."""
    y, p, groups = np.asarray(y), np.asarray(p), np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by_g = [np.where(inv == g)[0] for g in range(len(uniq))]
    rng = np.random.RandomState(seed)
    accs, f1s = [], []
    for _ in range(n_boot):
        pick = rng.randint(0, len(uniq), len(uniq))
        idx = np.concatenate([idx_by_g[g] for g in pick])
        cm = core_metrics(y[idx], p[idx])
        accs.append(cm["accuracy"])
        f1s.append(cm["macro_f1"])
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {"accuracy_ci": [float(np.percentile(accs, lo)), float(np.percentile(accs, hi))],
            "macro_f1_ci": [float(np.percentile(f1s, lo)), float(np.percentile(f1s, hi))]}


def mcnemar_test(y, pred_a, pred_b) -> dict:
    """Exact McNemar test on paired predictions (a vs b)."""
    y, a, b = map(np.asarray, (y, pred_a, pred_b))
    a_ok, b_ok = a == y, b == y
    n01 = int((a_ok & ~b_ok).sum())  # a right, b wrong
    n10 = int((~a_ok & b_ok).sum())
    n = n01 + n10
    pval = float(binomtest(n01, n, 0.5).pvalue) if n > 0 else 1.0
    return {"a_only_correct": n01, "b_only_correct": n10, "p_value": pval}
