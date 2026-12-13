"""Bangla Unicode / orthographic normalisation.

Why this matters here
---------------------
* The Bangla nukta letters ``য় ড় ঢ়`` exist both as single code points
  (U+09DF/U+09DC/U+09DD) and as base+nukta sequences. BanglaBERT's vocabulary
  only contains the decomposed form, so without normalisation ~44% of the
  questions contain an ``[UNK]`` token (measured; see the preprocessing report).
  These three code points are Unicode *composition exclusions*, so plain NFC
  maps them to the decomposed sequence.
* Curly quotes / em-dashes are also out-of-vocabulary for BanglaBERT.
* Digits appear in both Bangla (০-৯) and ASCII (0-9) forms; they are unified to
  Bangla digits so the same number is a single token type.
* Zero-width characters (ZWJ/ZWNJ/ZWSP/BOM/soft hyphen) are invisible typing
  artefacts that split otherwise identical words.

Each step is a small pure function so it can be unit-tested and ablated.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

BN_DIGITS = "০১২৩৪৫৬৭৮৯"
ASCII_TO_BN_DIGIT = str.maketrans("0123456789", BN_DIGITS)
BN_TO_ASCII_DIGIT = str.maketrans(BN_DIGITS, "0123456789")

ZERO_WIDTH = re.compile("[​‌‍⁠﻿­]")
CONTROL = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f]")
WHITESPACE = re.compile(r"\s+")
URL = re.compile(r"https?://\S+|www\.\S+")
HTML_TAG = re.compile(r"<[^>]{1,40}>")

PUNCT_MAP = {
    "“": '"', "”": '"', "„": '"', "«": '"', "»": '"',
    "‘": "'", "’": "'", "‚": "'", "`": "'", "´": "'",
    "–": "-", "—": "-", "―": "-", "−": "-", "‐": "-", "‑": "-",
    "…": "...", "॥": "।", " ": " ", " ": " ", " ": " ",
    "？": "?", "！": "!", "，": ",",
}
PUNCT_TABLE = str.maketrans(PUNCT_MAP)

# A pipe or a full stop right after a Bangla letter is very often a mistyped dari.
PIPE_AS_DARI = re.compile(r"(?<=[ঀ-৿])\s*\|")


def nfc_re(pattern: str, flags: int = 0) -> "re.Pattern":
    """Compile a regex after NFC-normalising it, so literal Bangla in source code
    (which may use precomposed nukta letters) matches normalised text."""
    return re.compile(unicodedata.normalize("NFC", pattern), flags)


def unicode_nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def remove_invisible(text: str) -> str:
    return CONTROL.sub(" ", ZERO_WIDTH.sub("", text))


def normalize_punctuation(text: str) -> str:
    text = text.translate(PUNCT_TABLE)
    text = PIPE_AS_DARI.sub("।", text)
    text = re.sub(r"\s+([।?!,;:])", r"\1", text)          # no space before punctuation
    text = re.sub(r"([।?!])(?=[^\s।?!\"')\]])", r"\1 ", text)  # space after sentence end
    text = re.sub(r"-{2,}", "-", text)
    text = re.sub(r"\.{4,}", "...", text)
    return text


def unify_digits(text: str, target: str = "bn") -> str:
    return text.translate(ASCII_TO_BN_DIGIT if target == "bn" else BN_TO_ASCII_DIGIT)


def collapse_whitespace(text: str) -> str:
    return WHITESPACE.sub(" ", text).strip()


def strip_markup(text: str) -> str:
    return HTML_TAG.sub(" ", URL.sub(" ", text))


@dataclass
class BanglaNormalizer:
    """Configurable, ordered normalisation pipeline."""

    nfc: bool = True
    invisible: bool = True
    markup: bool = True
    punctuation: bool = True
    digits: str | None = "bn"  # "bn", "ascii" or None
    whitespace: bool = True
    stats: dict = field(default_factory=dict)

    def __call__(self, text) -> str:
        if text is None:
            return ""
        text = str(text)
        if text.strip().lower() in {"nan", "none", "null"}:
            return ""
        steps = [
            ("nfc", self.nfc, unicode_nfc),
            ("invisible", self.invisible, remove_invisible),
            ("markup", self.markup, strip_markup),
            ("punctuation", self.punctuation, normalize_punctuation),
            ("digits", self.digits is not None, lambda t: unify_digits(t, self.digits)),
            ("whitespace", self.whitespace, collapse_whitespace),
        ]
        for name, enabled, fn in steps:
            if not enabled:
                continue
            new = fn(text)
            if new != text:
                self.stats[name] = self.stats.get(name, 0) + 1
            text = new
        return text


DEFAULT_NORMALIZER = BanglaNormalizer()


def normalize(text) -> str:
    return DEFAULT_NORMALIZER(text)
