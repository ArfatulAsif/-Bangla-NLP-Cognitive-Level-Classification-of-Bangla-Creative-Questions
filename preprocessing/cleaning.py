"""Field-level cleaning: question/stimulus text and metadata canonicalisation."""
from __future__ import annotations

import re

from preprocessing.text_normalizer import BN_TO_ASCII_DIGIT, nfc_re, normalize
from utils.constants import SUB_SUBJECT_MAP

# "ক." "(ক)" "ক)" "১." "(২)" at the start of a sub-question.
SLOT_MARKER = nfc_re(r"^\s*(?:[\(\[]?\s*[কখগঘ]\s*[\)\]\.:।]|[\(\[]?\s*[০-৯0-9]{1,2}\s*[\)\]\.:।])\s*")
# trailing marks like "২" / "4" that are score annotations, only when separated by space
TRAILING_MARK = nfc_re(r"\s+[০-৯0-9]\s*$")


def restore_excel_apostrophe(text: str) -> str:
    """Excel swallows a leading apostrophe ("'আমার পথ' প্রবন্ধে" -> "আমার পথ' প্রবন্ধে").
    If the first quote in the text is a closing one with no opener, restore it."""
    if text.count("'") % 2 == 1 and not text.startswith(("'", '"')):
        first = text.find("'")
        # the unmatched quote closes a short title at the very start of the question
        if 0 < first <= 40 and '"' not in text[:first]:
            return "'" + text
    return text


def clean_question(text: str) -> str:
    t = normalize(text)
    t = SLOT_MARKER.sub("", t)
    t = TRAILING_MARK.sub("", t)
    t = restore_excel_apostrophe(t)
    return t.strip()


def clean_stimulus(text: str) -> str:
    return normalize(text)


def normalize_class(v: str) -> str:
    s = str(v).translate(BN_TO_ASCII_DIGIT).strip().upper()
    s = re.sub(r"^CLASS\s*", "", s)
    s = re.sub(r"\.0$", "", s)
    if "HSC" in s:
        return "HSC"
    if "SSC" in s:
        return "SSC"
    m = re.search(r"\d+", s)
    return m.group(0) if m else "Unknown"


def normalize_year(v: str) -> str:
    s = str(v).translate(BN_TO_ASCII_DIGIT)
    m = re.search(r"(19|20)\d{2}", s)
    return m.group(0) if m else ""


BOARD_CITIES = r"dhaka|rajshahi|jess?ore|jashore|joshore|comilla|cumilla|chattogram|chittagong|barishal|sylhet|dinajpur|mymen|ঢাকা|রাজশাহী|যশোর|কুমিল্লা|চট্টগ্রাম|বরিশাল|সিলেট|দিনাজপুর|ময়মনসিংহ|ময়মনসিংহ"


def source_type(v: str) -> str:
    s = normalize(v).lower()
    if not s:
        return "Unknown"
    if nfc_re(r"model\s*test|মডেল\s*টেস্ট").search(s):
        return "Model test"
    if nfc_re(r"board|বোর্ড|বাকাশিবো").search(s):
        return "Board exam"
    if nfc_re(r"text\s*book|টেক্সটবুক|পাঠ্যবই|অনুশীলনী").search(s):
        return "Textbook"
    if nfc_re(r"guide|গাইড|study").search(s):
        return "Guidebook"
    if nfc_re(r"school|college|cadet|স্কুল|কলেজ|বিদ্যালয়|বিদ্যালয়|ক্যাডেট|zilla|একাডেমি|academy").search(s):
        return "School/College exam"
    if nfc_re(BOARD_CITIES).search(s):
        return "Board exam"
    return "Other"


def normalize_sub_subject(raw_subject: str, subject_code: str, subject_name: str) -> str:
    s = normalize(raw_subject)
    for k, v in SUB_SUBJECT_MAP.items():
        if normalize(k) == s:
            return v
    return subject_name
