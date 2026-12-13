"""Sparse feature construction for the classical (non-neural) models.

Blocks (each enabled according to the input setting):
* question  : word 1-2-gram TF-IDF (cue-preserving stop-words + light stemming)
              + char_wb 2-5-gram TF-IDF (robust to Bangla inflection / spelling)
* stimulus  : word 1-2-gram TF-IDF on the Uddipok
* slot      : one-hot of the sub-question slot (ক/খ/গ/ঘ)
* cues      : one-hot question-type cues (interrogative, directive, stimulus-reference)
              - used by the Bloom-verb-weighted model
* overlap   : question/stimulus lexical-overlap features (stimulus settings only)

``cue_boost`` multiplies the TF-IDF columns of Bloom cue terms (the ETFPOS-IDF
idea of Gani et al. 2024: up-weight cognitive action verbs).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

from modeling.common.data import SETTING_SPEC, shuffled_stimuli
from preprocessing.question_cues import _DIR, _INT, extract_cues
from preprocessing.tokenizer import analyze, word_tokenize
from preprocessing.features import overlap_features


def _word_analyzer(text):
    return analyze(text, remove_stopwords=True, stem=True)


def cue_terms(questions: list[str]) -> set[str]:
    """Stemmed tokens that occur inside a matched Bloom cue span."""
    terms = set()
    for q in questions:
        for _, _, _, rx in _INT + _DIR:
            for m in rx.finditer(q):
                terms.update(_word_analyzer(m.group(0)))
    return {t for t in terms if t not in {"?", "।"}}


class SparseFeatureBuilder:
    def __init__(self, setting: str, use_cues: bool = False, cue_boost: float = 1.0, char_ngrams: bool = True,
                 slot_weight: float = 1.0, shuffle_seed: int = 0):
        self.spec = SETTING_SPEC[setting]
        self.setting = setting
        self.use_cues = use_cues
        self.cue_boost = cue_boost
        self.char_ngrams = char_ngrams
        self.slot_weight = slot_weight
        self.shuffle_seed = shuffle_seed

    def _stim(self, df):
        if self.spec["stimulus"] == "shuffled":
            return shuffled_stimuli(df, self.shuffle_seed).tolist()
        return df["stimulus"].tolist()

    def fit(self, df: pd.DataFrame):
        if self.spec["question"]:
            q = df["question"].tolist()
            self.qw = TfidfVectorizer(analyzer=_word_analyzer, ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=60000)
            self.qw.fit(q)
            if self.char_ngrams:
                self.qc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=80000)
                self.qc.fit(q)
            if self.cue_boost != 1.0:
                terms = cue_terms(q)
                vocab = self.qw.vocabulary_
                self.boost_cols = np.array(sorted(i for t, i in vocab.items() if any(w in terms for w in t.split(" "))))
                self.n_cue_terms = len(terms)
            if self.use_cues:
                c = self._cue_frame(df)
                self.cue_enc = OneHotEncoder(handle_unknown="ignore").fit(c)
        if self.spec["stimulus"]:
            self.sw = TfidfVectorizer(analyzer=_word_analyzer, ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=60000)
            self.sw.fit(df["stimulus"].drop_duplicates().tolist())
        if self.spec["slot"]:
            self.slot_enc = OneHotEncoder(handle_unknown="ignore").fit(df[["slot"]])
        return self

    @staticmethod
    def _cue_frame(df):
        rows = []
        for q in df["question"]:
            c = extract_cues(q)
            rows.append({"inter": c.interrogative, "dir": c.directive, "qtype": c.qtype, "ref": str(c.refers_stimulus)})
        return pd.DataFrame(rows)

    def transform(self, df: pd.DataFrame):
        blocks = []
        if self.spec["question"]:
            q = df["question"].tolist()
            Xw = self.qw.transform(q).tocsc()
            if self.cue_boost != 1.0 and len(self.boost_cols):
                scale = np.ones(Xw.shape[1])
                scale[self.boost_cols] = self.cue_boost
                Xw = Xw @ sp.diags(scale)
            blocks.append(Xw.tocsr())
            if self.char_ngrams:
                blocks.append(self.qc.transform(q))
            if self.use_cues:
                blocks.append(self.cue_enc.transform(self._cue_frame(df)))
        if self.spec["stimulus"]:
            stim = self._stim(df)
            blocks.append(self.sw.transform(stim))
            if self.spec["question"]:
                ov = np.array([[f["qs_overlap_ratio"], f["qs_jaccard"]] for f in
                               (overlap_features(q, s) for q, s in zip(df["question"], stim))])
                blocks.append(sp.csr_matrix(ov))
        if self.spec["slot"]:
            blocks.append(self.slot_enc.transform(df[["slot"]]) * self.slot_weight)
        return sp.hstack(blocks).tocsr()
