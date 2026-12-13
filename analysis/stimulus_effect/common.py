"""Shared helpers for the stimulus-effect analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd

from utils import paths
from utils.constants import LABELS

OUT = paths.STIMULUS_ANALYSIS_DIR / "report"
FIGS = OUT / "figures"
TABLES = OUT / "tables"
K = len(LABELS)
LN2 = np.log(2)


def ensure_out():
    for d in (OUT, FIGS, TABLES):
        paths.ensure_dir(d)


def entropy_bits(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def heldout_conditional_entropy(train_keys, train_y, test_keys, test_y, alpha: float = 0.5) -> np.ndarray:
    """Per-item -log2 P_train(y | key) on test items (lookup-table predictive family,
    additive smoothing backing off to the marginal). Mean = held-out H(Y|X) in bits."""
    prior = np.bincount(train_y, minlength=K) + alpha
    prior = prior / prior.sum()
    tab: dict = {}
    for k, y in zip(train_keys, train_y):
        tab.setdefault(k, np.zeros(K))[y] += 1
    out = np.empty(len(test_y))
    for i, (k, y) in enumerate(zip(test_keys, test_y)):
        c = tab.get(k)
        p = prior if c is None else (c + alpha * K * prior) / (c.sum() + alpha * K)
        out[i] = -np.log2(p[y])
    return out


def cluster_bootstrap_mean(values: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 0):
    """Mean and 95% CI resampling whole creative questions; values may be (n,) or (n, m)."""
    uniq, inv = np.unique(groups, return_inverse=True)
    sums = np.zeros((len(uniq),) + values.shape[1:])
    np.add.at(sums, inv, values)
    counts = np.bincount(inv)
    rng = np.random.RandomState(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.randint(0, len(uniq), len(uniq))
        boots.append(sums[pick].sum(0) / counts[pick].sum())
    boots = np.array(boots)
    return values.mean(0), np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0), boots


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    from scipy.stats import chi2_contingency

    ct = pd.crosstab(x, y)
    chi2 = chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum()
    r, k = ct.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


def load_data():
    from modeling.common.data import load_split

    return {s: load_split(s) for s in ("train", "val", "test")}
