"""Parse and verify Bloom-level annotations.

Raw label cells contain variants such as ``C1``, ``C1 – Remember``,
``C3 – Analyze`` (code and name disagree), ``C4 – Evaluate`` or even
mis-pasted question text. The *code* (C1..C4) is treated as authoritative
because it is what annotators selected; disagreements between code and the
attached name are logged for the label-verification audit.
"""
from __future__ import annotations

import re

from utils.constants import LABELS

LABEL_RE = re.compile(r"^\s*[Cc]\s*([1-6])\b")
NAME_OF = {"remember": 1, "understand": 2, "apply": 3, "analyze": 4, "analyse": 4, "evaluate": 5, "create": 6}


def parse_label(raw) -> tuple[str | None, str]:
    """Return (label, note). label is None when the cell is not a valid C1-C4 code."""
    if raw is None:
        return None, "missing"
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return None, "missing"
    m = LABEL_RE.match(s)
    if not m:
        return None, "not_a_label"
    level = int(m.group(1))
    if level > 4:
        return None, f"out_of_scheme_C{level}"
    label = f"C{level}"
    note = "ok"
    name = re.sub(r"^\s*[Cc]\s*\d\s*[-–—:]*\s*", "", s).strip().lower()
    if name:
        named = NAME_OF.get(name)
        if named is not None and named != level:
            note = f"code_name_mismatch({s})"
        else:
            note = "ok_with_name"
    assert label in LABELS
    return label, note


def is_label_like(cell) -> bool:
    return parse_label(cell)[0] is not None
