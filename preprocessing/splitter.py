"""Leakage-safe, stratified data splitting.

* Unit of splitting = near-duplicate **stimulus group** (all four sub-questions
  of a creative question, and any re-published copies, stay together).
* Stratification key = subject x "has a non-canonical label" so every split has
  the same subject mix and the same share of the rare, informative cases.
* Implemented with ``StratifiedGroupKFold`` (20 folds -> 14/3/3 = 70/15/15).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def assign_splits(cq: pd.DataFrame, seed: int = 42, n_folds: int = 20,
                  train_folds: int = 14, val_folds: int = 3) -> pd.Series:
    strata = cq["subject_code"] + "|" + cq["has_noncanonical"].astype(int).astype(str)
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold = np.full(len(cq), -1)
    for f, (_, test_idx) in enumerate(sgkf.split(cq, strata, groups=cq["group_id"])):
        fold[test_idx] = f
    rng = np.random.RandomState(seed)
    order = rng.permutation(n_folds)
    role = {}
    for i, f in enumerate(order):
        role[f] = "train" if i < train_folds else ("val" if i < train_folds + val_folds else "test")
    return pd.Series([role[f] for f in fold], index=cq.index, name="split")


def cv_folds(cq: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> pd.Series:
    """Group-aware stratified K-fold ids (for cross-validated classical models)."""
    strata = cq["subject_code"] + "|" + cq["has_noncanonical"].astype(int).astype(str)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.full(len(cq), -1)
    for f, (_, idx) in enumerate(sgkf.split(cq, strata, groups=cq["group_id"])):
        fold[idx] = f
    return pd.Series(fold, index=cq.index, name="cv_fold")
