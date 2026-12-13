"""Data access and *input settings* shared by every model.

A setting decides which parts of a Srijonshil item the model may see:

=============  ==========  ====  ==================
setting        question    slot  stimulus
=============  ==========  ====  ==================
q              yes         no    -
q_slot         yes         yes   -
sq             yes         no    own
sq_slot        yes         yes   own
s / s_slot     no          -/yes own
shufs_q(_slot) yes         -/yes mismatched (control)
slot           no          yes   -
=============  ==========  ====  ==================

``shufs_*`` replaces each creative question's stimulus with the stimulus of a
*different* creative question of the same subject (a within-subject
derangement). It keeps the length/style/subject distribution of stimuli but
breaks the specific stimulus-question link, so (sq - shufs_q) isolates the
information carried by the *matching* stimulus.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from utils import paths
from utils.constants import LABEL2ID, SLOT_BN

SETTING_SPEC = {
    "q": dict(question=True, slot=False, stimulus=None),
    "q_slot": dict(question=True, slot=True, stimulus=None),
    "sq": dict(question=True, slot=False, stimulus="own"),
    "sq_slot": dict(question=True, slot=True, stimulus="own"),
    "s": dict(question=False, slot=False, stimulus="own"),
    "s_slot": dict(question=False, slot=True, stimulus="own"),
    "shufs_q": dict(question=True, slot=False, stimulus="shuffled"),
    "shufs_q_slot": dict(question=True, slot=True, stimulus="shuffled"),
    "slot": dict(question=False, slot=True, stimulus=None),
}


def load_split(name: str) -> pd.DataFrame:
    df = pd.read_csv(paths.SPLITS_DIR / f"{name}.csv", keep_default_na=False)
    df["label_id"] = df["label"].map(LABEL2ID)
    return df


def load_splits() -> dict[str, pd.DataFrame]:
    return {s: load_split(s) for s in ("train", "val", "test")}


def load_all() -> pd.DataFrame:
    df = pd.read_csv(paths.SUBQUESTIONS_CSV, keep_default_na=False)
    df["label_id"] = df["label"].map(LABEL2ID)
    return df


def shuffled_stimuli(df: pd.DataFrame, seed: int = 0) -> pd.Series:
    """Within-subject derangement of stimuli at the creative-question level."""
    rng = np.random.RandomState(seed)
    out = df["stimulus"].copy()
    for subj, d in df.groupby("subject_code"):
        cq = d.drop_duplicates("qid")[["qid", "stimulus"]].reset_index(drop=True)
        n = len(cq)
        if n < 2:
            continue
        perm = rng.permutation(n)
        # fix points: rotate them so no question keeps its own stimulus
        fixed = np.where(perm == np.arange(n))[0]
        for i in fixed:
            j = (i + 1) % n
            perm[i], perm[j] = perm[j], perm[i]
        mapping = dict(zip(cq["qid"], cq["stimulus"].values[perm]))
        out.loc[d.index] = d["qid"].map(mapping)
    return out


@dataclass
class Inputs:
    """Model-agnostic view of a dataframe under one setting."""

    text_a: list[str]          # question (optionally slot-prefixed); "" if not used
    text_b: list[str] | None   # stimulus or None
    slot_idx: np.ndarray        # 0..3 (always provided; models use it only if setting.slot)
    use_slot: bool
    use_question: bool
    labels: np.ndarray
    item_ids: list[str]


def slot_prefix(slot: str) -> str:
    return f"{SLOT_BN[slot]})"


def build_inputs(df: pd.DataFrame, setting: str, slot_as_text: bool = True, shuffle_seed: int = 0) -> Inputs:
    spec = SETTING_SPEC[setting]
    q = df["question"].tolist() if spec["question"] else [""] * len(df)
    if spec["slot"] and slot_as_text:
        q = [f"{slot_prefix(s)} {x}".strip() for s, x in zip(df["slot"], q)]
    if spec["stimulus"] == "own":
        b = df["stimulus"].tolist()
    elif spec["stimulus"] == "shuffled":
        b = shuffled_stimuli(df, shuffle_seed).tolist()
    else:
        b = None
    return Inputs(text_a=q, text_b=b, slot_idx=df["slot_idx"].to_numpy(), use_slot=spec["slot"],
                  use_question=spec["question"], labels=df["label_id"].to_numpy(), item_ids=df["item_id"].tolist())
