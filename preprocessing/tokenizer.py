"""Bangla word / sentence tokenisation, cue-preserving stop-words and a light
rule-based stemmer (used by the classical and RNN models; transformers use
their own sub-word tokenisers on the normalised text).

Design note: *cue-preserving* stop-word list
--------------------------------------------
Generic Bangla stop-word lists remove interrogatives (কী, কে, কেন, কীভাবে,
কোন) and directive verbs (করো, লেখ, দাও). In cognitive-level classification
these words ARE the signal (e.g. "কী?" vs "কেন?" vs "বিশ্লেষণ করো"), so this
list only contains function words that carry no Bloom-level information.
"""
from __future__ import annotations

import re
import unicodedata

BN_LETTER = "ঀ-৿"
WORD_RE = re.compile(rf"[{BN_LETTER}]+|[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[?।!]")
SENT_SPLIT_RE = re.compile(r"(?<=[।?!])\s+")

# Function words with no cognitive-level signal. Interrogatives and imperative
# verbs are deliberately NOT included (see module docstring).
STOPWORDS = set(
    """
    ও এবং আর এ এই সেই ওই যে যা যার যাকে তা তার তাদের তাকে তিনি তাঁর তাঁরা তারা তাহার তাহা
    সে সেটি সেটা এটি এটা ওটা ওটি ইহা উহা আমি আমরা আমাদের আমার তুমি তোমার তোমাদের আপনি আপনার
    একটি একটা এক কোনো কিছু সব সকল সমস্ত অনেক বহু প্রতি জন্য জন্যে থেকে হতে হইতে দিয়ে দ্বারা
    কাছে মধ্যে ভিতর ভেতর উপর ওপর নিচে পরে আগে সাথে সঙ্গে সহ বা অথবা কিংবা নয় না নাই নি
    হয় হয়ে হয়েছে হয়েছিল হবে ছিল ছিলেন আছে আছেন রয়েছে থাকে থাকা থাকেন হলো হল হলে হইল
    যদি তবে তবু তাই কারণ যেমন তেমন যখন তখন এখন এখানে সেখানে এমন এরূপ এর ের
    """.split()
)

# Ordered longest-first so the most specific suffix is stripped.
SUFFIXES = sorted(
    """
    গুলোকে গুলোতে গুলোর গুলো গুলি গুলিকে দেরকে দের রা েরা টিকে টির টিতে টি টাকে টার টা খানা খানি
    কে তে য় ে র ের এর েও ও ই
    """.split(),
    key=len,
    reverse=True,
)
MIN_STEM = 2

# Lexicons are NFC-normalised so they match normalised text (decomposed nukta letters).
STOPWORDS = {unicodedata.normalize("NFC", w) for w in STOPWORDS}
SUFFIXES = sorted({unicodedata.normalize("NFC", s) for s in SUFFIXES}, key=len, reverse=True)


def word_tokenize(text: str) -> list[str]:
    return WORD_RE.findall(text or "")


def sent_tokenize(text: str) -> list[str]:
    return [s for s in SENT_SPLIT_RE.split(text or "") if s.strip()]


def light_stem(token: str) -> str:
    """Strip one inflectional suffix (case / plural / classifier), keep >=2 chars."""
    for suf in SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= MIN_STEM:
            return token[: -len(suf)]
    return token


def analyze(text: str, remove_stopwords: bool = True, stem: bool = True) -> list[str]:
    """Analyzer used by TF-IDF vectorisers and the word-level RNN vocabularies."""
    toks = word_tokenize(text)
    if remove_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    if stem:
        toks = [light_stem(t) for t in toks]
    return toks


def content_tokens(text: str) -> set[str]:
    """Stemmed, stop-word-free word set used for question/stimulus overlap."""
    return {t for t in analyze(text) if len(t) > 1 and t not in {"?", "।", "!"}}
