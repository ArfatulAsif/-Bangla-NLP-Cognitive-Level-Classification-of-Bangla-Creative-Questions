"""Rule-based question-type classifier (Bloom action-verb rules).

Slot-blind (``q``): the question-type cue (interrogative / directive verb,
see ``preprocessing/question_cues.py``) is mapped to the Bloom level that
textbook Bloom-verb tables assign to it; an explanation/identification that is
anchored to the stimulus is promoted to C3 (applying knowledge to a new
situation).

Slot-aware (``q_slot``): NCTB template level of the slot, overridden only by
strong cues: খ with a pure recall cue -> C1; গ that does not reference the
stimulus -> C2.

Probabilities: P(true level | rule output) estimated on the training split with
Laplace smoothing, so log-loss / calibration are comparable with learned models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from modeling.common.experiment import BaseClassifier
from preprocessing.question_cues import extract_cues, rule_based_level
from utils.constants import LABEL2ID, LABELS, SLOT_CANONICAL_LABEL

RECALL_CUES = {"kake_bole", "ki", "ke", "koto", "kokhon", "kothay", "kon", "mention_list"}


def slot_rule(question: str, slot: str) -> str:
    c = extract_cues(question)
    if slot == "kha" and c.qtype in RECALL_CUES:
        return "C1"
    if slot == "ga" and not c.refers_stimulus:
        return "C2"
    return SLOT_CANONICAL_LABEL[slot]


class RuleBasedQuestionType(BaseClassifier):
    name = "rule_based"
    SUPPORTED = ("q", "q_slot", "slot")

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.cond = None

    def _rule(self, df: pd.DataFrame, setting: str) -> np.ndarray:
        if setting not in self.SUPPORTED:
            raise ValueError(f"rule-based model does not use the stimulus; supported: {self.SUPPORTED}")
        if setting == "q":
            out = [rule_based_level(q) for q in df["question"]]
        elif setting == "q_slot":
            out = [slot_rule(q, s) for q, s in zip(df["question"], df["slot"])]
        else:
            out = [SLOT_CANONICAL_LABEL[s] for s in df["slot"]]
        return np.array([LABEL2ID[o] for o in out])

    def fit(self, train_df, val_df, setting):
        r = self._rule(train_df, setting)
        y = train_df["label_id"].to_numpy()
        cond = np.full((len(LABELS), len(LABELS)), self.alpha)
        np.add.at(cond, (r, y), 1)
        self.cond = cond / cond.sum(1, keepdims=True)
        val_r = self._rule(val_df, setting)
        acc = float((val_r == val_df["label_id"].to_numpy()).mean()) if len(val_df) else float("nan")
        return {"history": [], "info": {"val_rule_accuracy": acc}}

    def predict_proba(self, df, setting):
        return self.cond[self._rule(df, setting)]

    def hyperparameters(self):
        return {"laplace_alpha": self.alpha, "rules": "preprocessing/question_cues.py + slot_rule()"}
