"""Unit tests for the Bangla preprocessing pipeline and the processed data invariants.

    python -m pytest tests -q
"""
from __future__ import annotations

import unicodedata

import pandas as pd
import pytest

from preprocessing.cleaning import clean_question, source_type
from preprocessing.label_normalizer import parse_label
from preprocessing.question_cues import extract_cues
from preprocessing.text_normalizer import normalize
from preprocessing.tokenizer import analyze, content_tokens
from utils.constants import LABELS, SLOT_CANONICAL_LABEL, SLOTS
from utils.paths import SPLITS_DIR, SUBQUESTIONS_CSV


# ----------------------------------------------------------------------------- text normalisation
class TestNormalizer:
    def test_nfc_is_idempotent(self):
        s = "উদ্দীপকের রহিম সাহেবের ব্যবসায়টি কোন ধরনের?"
        assert normalize(normalize(s)) == normalize(s)

    def test_precomposed_nukta_letters_are_unified(self):
        # U+09DF (য়) is a composition exclusion: NFC keeps it decomposed as য + ়
        assert normalize("য়") == normalize("য়") == "য়"
        assert unicodedata.is_normalized("NFC", normalize("ড়ঢ়য়"))

    def test_invisible_characters_removed(self):
        assert "‌" not in normalize("ক‌খ")
        assert "﻿" not in normalize("﻿প্রশ্ন")

    def test_digits_unified_to_bangla(self):
        assert normalize("১২3") == "১২৩"

    def test_punctuation_and_whitespace(self):
        out = normalize("“উদ্ধৃতি”  —   শেষ")
        assert out == '"উদ্ধৃতি" - শেষ'

    @pytest.mark.parametrize("value", [None, float("nan"), ""])
    def test_empty_inputs(self, value):
        assert normalize(value) == ""


# ----------------------------------------------------------------------------- labels
class TestLabelParser:
    @pytest.mark.parametrize("raw, expected", [
        ("C1", "C1"), ("c2", "C2"), ("C2 (অনুধাবন)", "C2"), ("c3-প্রয়োগ", "C3"), ("C4", "C4")])
    def test_valid_codes(self, raw, expected):
        assert parse_label(raw)[0] == expected

    def test_code_is_authoritative_over_name(self):
        label, note = parse_label("C1 উচ্চতর দক্ষতা")
        assert label == "C1"
        assert note != "missing"

    @pytest.mark.parametrize("raw", [None, "", "জ্ঞান", "C5"])
    def test_invalid_or_missing(self, raw):
        assert parse_label(raw)[0] is None


# ----------------------------------------------------------------------------- question cleaning & cues
class TestQuestionCues:
    def test_slot_marker_stripped(self):
        assert clean_question("ক) ব্যবসায় কী?") == "ব্যবসায় কী?"
        assert clean_question("খ. একমালিকানা ব্যবসায় বলতে কী বোঝ?").startswith("একমালিকানা")

    @pytest.mark.parametrize("question, qtype", [
        ("ব্যবসায় কী?", "ki"),
        ("একমালিকানা ব্যবসায় বলতে কী বোঝ?", "bolte_ki_bojh"),
        ("উদ্দীপকের রহিম সাহেবের ব্যবসায়টি কোন ধরনের? ব্যাখ্যা করো।", "explain"),
        ("রহিম সাহেবের সিদ্ধান্তটি কতটা যৌক্তিক? মূল্যায়ন করো।", "evaluate"),
        ("তুমি কি একমত? যুক্তি দাও।", "agree"),
    ])
    def test_question_type(self, question, qtype):
        assert extract_cues(question).qtype == qtype

    def test_directive_takes_precedence_over_interrogative(self):
        c = extract_cues("উদ্দীপকের ব্যবসায়টি কোন ধরনের? ব্যাখ্যা করো।")
        assert c.interrogative == "kon" and c.directive == "explain" and c.qtype == "explain"

    def test_stimulus_reference(self):
        assert extract_cues("উদ্দীপকের ঘটনাটি ব্যাখ্যা করো।").refers_stimulus
        assert not extract_cues("ব্যবসায় কী?").refers_stimulus


class TestTokenizer:
    def test_suffix_stripping(self):
        toks = analyze("শিক্ষার্থীরা বিদ্যালয়ে যায়।")
        assert "শিক্ষার্থী" in toks

    def test_cue_words_are_not_stopwords(self):
        toks = content_tokens("উদ্দীপকের রহিম সাহেবের ব্যবসায়টি কোন ধরনের?")
        assert "কোন" in toks  # interrogatives carry the Bloom cue and must survive


def test_source_type():
    assert source_type("ঢাকা বোর্ড ২০১৯") == "Board exam"
    assert source_type("পাঠ্যবই") == "Textbook"


# ----------------------------------------------------------------------------- processed data invariants
needs_data = pytest.mark.skipif(not SUBQUESTIONS_CSV.exists(), reason="run `python -m preprocessing.pipeline` first")


@needs_data
class TestProcessedData:
    @pytest.fixture(scope="class")
    def sq(self):
        return pd.read_csv(SUBQUESTIONS_CSV)

    @pytest.fixture(scope="class")
    def splits(self):
        return {s: pd.read_csv(SPLITS_DIR / f"{s}.csv") for s in ("train", "val", "test")}

    def test_labels_and_slots_valid(self, sq):
        assert set(sq["label"]) <= set(LABELS)
        assert set(sq["slot"]) <= set(SLOTS)
        assert sq["question"].notna().all() and (sq["question"].str.len() > 0).all()

    def test_item_ids_unique(self, sq):
        assert sq["item_id"].is_unique

    def test_canonical_flag_consistent(self, sq):
        canon = sq["slot"].map(SLOT_CANONICAL_LABEL) == sq["label"]
        assert (canon.astype(int) == sq["is_canonical"]).all()

    def test_text_is_normalised(self, sq):
        sample = sq["question"].head(500)
        assert all(normalize(q) == q for q in sample)

    def test_no_group_leakage_across_splits(self, splits):
        g = {s: set(d["group_id"]) for s, d in splits.items()}
        assert not (g["train"] & g["val"]) and not (g["train"] & g["test"]) and not (g["val"] & g["test"])

    def test_no_creative_question_split_across_sets(self, splits):
        q = {s: set(d["qid"]) for s, d in splits.items()}
        assert not (q["train"] & q["test"]) and not (q["train"] & q["val"])

    def test_split_sizes(self, splits, sq):
        assert sum(len(d) for d in splits.values()) == len(sq)
        assert 0.12 < len(splits["test"]) / len(sq) < 0.18
