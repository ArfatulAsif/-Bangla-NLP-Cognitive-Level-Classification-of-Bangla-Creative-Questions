"""Interpretable linguistic features of questions and stimuli.

Used by (a) the dataset EDA, (b) the stimulus-effect analysis
(``analysis/stimulus_effect``), and (c) as hand-crafted side features.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from preprocessing.question_cues import extract_cues
from preprocessing.text_normalizer import nfc_re
from preprocessing.tokenizer import content_tokens, sent_tokenize, word_tokenize

NUM_RE = nfc_re(r"[০-৯0-9]+")
PERSON_RE = nfc_re(r"জনাব|মি\.|মিসেস|সাহেব|বেগম|ডাক্তার|শিক্ষক|চেয়ারম্যান|চেয়ারম্যান")
QUOTE_RE = nfc_re(r"[\"']")
TABLE_RE = nfc_re(r"ছক|সারণি|চিত্র|টেবিল|তালিকা|[০-৯0-9]+\s*(টাকা|%|শতাংশ)")
MULTI_EVENT_RE = nfc_re(r"ঘটনা\s*[-–]?\s*[০-৯0-9]|দৃশ্যকল্প\s*[-–]?\s*[০-৯0-9]|\(i\)|\(ii\)|উদ্দীপক\s*[-–]?\s*[০-৯0-9]")
VERSE_RE = nfc_re(r"(\S+\s+){2,7}\S+\s*[,।]\s*(\S+\s+){2,7}\S+\s*[।,]?$")


def question_features(q: str) -> dict:
    c = extract_cues(q)
    toks = word_tokenize(q)
    return {
        "q_n_words": len([t for t in toks if t not in {"?", "।", "!"}]),
        "q_n_chars": len(q),
        "q_interrogative": c.interrogative,
        "q_directive": c.directive,
        "q_type": c.qtype,
        "q_refers_stimulus": int(c.refers_stimulus),
        "q_n_sentences": c.n_sentences,
    }


def stimulus_features(s: str) -> dict:
    toks = [t for t in word_tokenize(s) if t not in {"?", "।", "!"}]
    n = max(1, len(toks))
    return {
        "s_n_words": len(toks),
        "s_n_sentences": len(sent_tokenize(s)),
        "s_type_token_ratio": len(set(toks)) / n,
        "s_mean_word_len": float(np.mean([len(t) for t in toks])) if toks else 0.0,
        "s_numeric_density": len(NUM_RE.findall(s)) / n,
        "s_has_person": int(bool(PERSON_RE.search(s))),
        "s_has_quote": int(bool(QUOTE_RE.search(s))),
        "s_has_table_or_data": int(bool(TABLE_RE.search(s))),
        "s_multi_part": int(bool(MULTI_EVENT_RE.search(s))),
    }


def overlap_features(q: str, s: str) -> dict:
    qt, st = content_tokens(q), content_tokens(s)
    inter = qt & st
    return {
        "qs_overlap_ratio": len(inter) / max(1, len(qt)),      # share of question words found in stimulus
        "qs_jaccard": len(inter) / max(1, len(qt | st)),
        "qs_n_shared": len(inter),
    }


def add_features(sq: pd.DataFrame) -> pd.DataFrame:
    qf = pd.DataFrame([question_features(q) for q in sq["question"]], index=sq.index)
    sf_cache = {s: stimulus_features(s) for s in sq["stimulus"].unique()}
    sf = pd.DataFrame([sf_cache[s] for s in sq["stimulus"]], index=sq.index)
    of = pd.DataFrame([overlap_features(q, s) for q, s in zip(sq["question"], sq["stimulus"])], index=sq.index)
    return pd.concat([sq, qf, sf, of], axis=1)
