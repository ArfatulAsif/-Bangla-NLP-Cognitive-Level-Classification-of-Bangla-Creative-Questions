"""TF-IDF + Linear SVM (Yahya & Osman, 2011, adapted to Bangla).

Question: word 1-2-gram TF-IDF (cue-preserving stop-words, light stemming) +
char_wb 2-5-gram TF-IDF. Stimulus (if the setting allows): its own word TF-IDF
block + question/stimulus overlap. Slot: one-hot.
C is selected on the validation split; probabilities come from sigmoid
calibration (CalibratedClassifierCV, 3-fold) on the training split.
"""
from __future__ import annotations

from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC

from modeling.common.classical import SparseFeatureBuilder
from modeling.common.experiment import BaseClassifier


class TfidfLinearSVM(BaseClassifier):
    name = "tfidf_svm"

    def __init__(self, C_grid=(0.03, 0.1, 0.3, 1.0, 3.0), seed: int = 42):
        self.C_grid = C_grid
        self.seed = seed

    def fit(self, train_df, val_df, setting):
        self.fb = SparseFeatureBuilder(setting).fit(train_df)
        Xtr, ytr = self.fb.transform(train_df), train_df["label_id"].to_numpy()
        Xva, yva = self.fb.transform(val_df), val_df["label_id"].to_numpy()
        hist = []
        best = (-1, None)
        for C in self.C_grid:
            clf = LinearSVC(C=C, class_weight="balanced", random_state=self.seed, max_iter=5000).fit(Xtr, ytr)
            f1 = f1_score(yva, clf.predict(Xva), average="macro")
            hist.append({"param": C, "param_name": "C (inverse regularisation)", "val_macro_f1": f1})
            if f1 > best[0]:
                best = (f1, C)
        self.C = best[1]
        self.clf = CalibratedClassifierCV(LinearSVC(C=self.C, class_weight="balanced", random_state=self.seed,
                                                    max_iter=5000), cv=3, method="sigmoid").fit(Xtr, ytr)
        return {"history": hist, "info": {"best_C": self.C, "n_features": Xtr.shape[1]}}

    def predict_proba(self, df, setting):
        return self.clf.predict_proba(self.fb.transform(df))

    def hyperparameters(self):
        return {"C_grid": list(self.C_grid), "class_weight": "balanced", "word_ngrams": [1, 2],
                "char_wb_ngrams": [2, 5], "calibration": "sigmoid, 3-fold"}
