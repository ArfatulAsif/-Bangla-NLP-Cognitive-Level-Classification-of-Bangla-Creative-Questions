"""Duplicate handling and label-consistency audit.

1. **Exact duplicates** - a creative question whose normalised stimulus AND all
   four sub-questions are identical to an earlier one is removed (the same item
   re-published by several boards / guidebooks).
2. **Near-duplicate stimulus groups** - stimuli with character-n-gram cosine
   similarity >= threshold are merged into one ``group_id`` (union-find). The
   train/val/test split is made on these groups so that a re-worded copy of a
   test stimulus can never be seen in training (leakage control).
3. **Label-conflict audit** - identical (normalised) sub-question texts that
   received *different* Bloom levels. This quantifies annotation inconsistency
   and gives an empirical ceiling for any text-only classifier.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


def _hash(*parts: str) -> str:
    return hashlib.md5("␟".join(parts).encode("utf-8")).hexdigest()


def drop_exact_duplicates(cq: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    key = cq.apply(lambda r: _hash(r["stimulus"], r["q_ka"], r["q_kha"], r["q_ga"], r["q_gha"]), axis=1)
    dup_mask = key.duplicated(keep="first")
    first_of = {}
    kept_ids = []
    for k, qid, dup in zip(key, cq["qid"], dup_mask):
        if not dup:
            first_of[k] = qid
        kept_ids.append(first_of[k])
    dropped = cq[dup_mask].assign(duplicate_of=np.array(kept_ids)[dup_mask.values])
    return cq[~dup_mask].reset_index(drop=True), dropped


class _UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def near_duplicate_groups(texts: list[str], threshold: float = 0.85, k: int = 10) -> tuple[np.ndarray, pd.DataFrame]:
    """Union-find groups of texts whose char 3-5-gram TF-IDF cosine >= threshold."""
    n = len(texts)
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
    X = vec.fit_transform([t if t else "<empty>" for t in texts])
    nn = NearestNeighbors(n_neighbors=min(k, n), metric="cosine").fit(X)
    dist, idx = nn.kneighbors(X)
    uf = _UnionFind(n)
    pairs = []
    for i in range(n):
        for d, j in zip(dist[i], idx[i]):
            if j == i or not texts[i]:
                continue
            sim = 1.0 - d
            if sim >= threshold:
                uf.union(i, j)
                if i < j:
                    pairs.append((i, j, sim))
    groups = np.array([uf.find(i) for i in range(n)])
    return groups, pd.DataFrame(pairs, columns=["i", "j", "cosine"])


def label_conflicts(sq: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Identical question texts with more than one label."""
    g = sq.groupby("question")
    agg = g.agg(n=("label", "size"), n_labels=("label", "nunique"),
                labels=("label", lambda s: ",".join(f"{k}:{v}" for k, v in s.value_counts().items())),
                slots=("slot", lambda s: ",".join(sorted(set(s)))),
                subjects=("subject_code", lambda s: ",".join(sorted(set(s)))))
    rep = agg[agg["n"] > 1]
    conflicts = rep[rep["n_labels"] > 1].sort_values("n", ascending=False).reset_index()
    # Ceiling: best achievable accuracy of ANY function of the question text on
    # repeated questions = sum of majority-label counts / total.
    maj = g["label"].agg(lambda s: s.value_counts().iloc[0])
    ceiling = float(maj.sum() / len(sq))
    stats = {
        "n_unique_questions": int(len(agg)),
        "n_repeated_questions": int(len(rep)),
        "n_conflicting_questions": int(len(conflicts)),
        "n_items_in_conflicting_questions": int(conflicts["n"].sum()) if len(conflicts) else 0,
        "text_only_accuracy_ceiling": ceiling,
    }
    return conflicts, stats
