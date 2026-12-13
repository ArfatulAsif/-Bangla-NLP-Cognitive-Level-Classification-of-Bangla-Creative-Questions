"""Bloom-verb-weighted TF-IDF + Logistic Regression (ETFPOS-IDF-inspired).

Gani et al. (2024) obtained their best result (87.1% acc., beating fine-tuned
RoBERTa) with Logistic Regression over ETFPOS-IDF, a term weighting that
boosts verbs / Bloom action words. No reliable Bangla POS tagger is available
offline, so the boost is driven by the Bloom cue lexicon instead:
TF-IDF columns of terms occurring inside a matched cue span (কী, কেন,
ব্যাখ্যা, বিশ্লেষণ, মূল্যায়ন, একমত ...) are multiplied by ``boost``; explicit
one-hot cue features (interrogative, directive, question type,
stimulus-reference) are appended. ``C`` and ``boost`` are tuned on validation.
"""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from modeling.common.classical import SparseFeatureBuilder
from modeling.common.experiment import BaseClassifier


class BloomVerbWeightedLogReg(BaseClassifier):
    name = "bloom_verb_logreg"

    def __init__(self, C_grid=(0.3, 1.0, 3.0, 10.0, 30.0), boost_grid=(1.0, 2.0, 3.0), seed: int = 42):
        self.C_grid, self.boost_grid, self.seed = C_grid, boost_grid, seed

    def fit(self, train_df, val_df, setting):
        ytr, yva = train_df["label_id"].to_numpy(), val_df["label_id"].to_numpy()
        hist, best = [], (-1, None, None)
        for boost in self.boost_grid:
            fb = SparseFeatureBuilder(setting, use_cues=True, cue_boost=boost).fit(train_df)
            Xtr, Xva = fb.transform(train_df), fb.transform(val_df)
            for C in self.C_grid:
                clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(Xtr, ytr)
                f1 = f1_score(yva, clf.predict(Xva), average="macro")
                hist.append({"param": C, "param_name": "C", "group": boost, "group_name": "cue boost",
                             "val_macro_f1": f1})
                if f1 > best[0]:
                    best = (f1, boost, C, fb, clf)
        _, self.boost, self.C, self.fb, self.clf = best
        return {"history": hist, "info": {"best_C": self.C, "best_cue_boost": self.boost,
                                          "n_cue_terms": getattr(self.fb, "n_cue_terms", 0)}}

    def predict_proba(self, df, setting):
        return self.clf.predict_proba(self.fb.transform(df))

    def hyperparameters(self):
        return {"C_grid": list(self.C_grid), "cue_boost_grid": list(self.boost_grid), "class_weight": "balanced",
                "features": "word+char TF-IDF, cue-term boosting, cue one-hots, slot one-hot, stimulus TF-IDF"}
