"""Robust loader for the multi-tab Srijonshil workbook.

Workbook facts handled here (all verified on the raw file):
* Every tab has a two-row header: a merged group title, then the real column
  names (bilingual, e.g. ``প্রশ্ন আইডি (Question ID)``).
* One tab carries hundreds of empty duplicated columns (``ক.1``, ``ক.2`` ...).
* Some tabs have a stray trailing column (annotator notes or a duplicated label).
* A few rows are shifted into a ``question, label, rationale`` layout; these are
  repaired by sequential (question -> following label) pairing.
* Each tab is one subject domain; a tab may hold several sub-subjects.

Output: one record per creative question with canonical keys.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from preprocessing.label_normalizer import is_label_like
from utils.constants import SLOTS, SLOT_BN, SUBJECTS

META_KEYS = {
    "question_id": ["Question ID", "প্রশ্ন আইডি"],
    "class": ["(Class)", "শ্রেণি"],
    "subject": ["(Subject)", "বিষয় (Subject)"],
    "chapter": ["Chapter", "অধ্যায়"],
    "topic": ["(Topic)", "বিষয়বস্তু"],
    "source": ["Source", "উৎস"],
    "year": ["Year", "সাল"],
    "stimulus": ["Stimulus", "উদ্দীপক"],
}


@dataclass
class RawCreativeQuestion:
    sheet: str
    subject_code: str
    row_index: int
    meta: dict
    stimulus: str
    questions: dict  # slot -> raw question text
    raw_labels: dict  # slot -> raw label cell
    notes: str = ""
    repaired: bool = False
    issues: list = field(default_factory=list)


def subject_code_for_sheet(sheet: str) -> str:
    for code, (kw, *_rest) in SUBJECTS.items():
        if kw.lower() in sheet.lower():
            return code
    raise KeyError(f"Unknown subject tab: {sheet!r}. Add it to utils.constants.SUBJECTS")


def _find_header_row(raw: pd.DataFrame) -> int:
    for i in range(min(10, len(raw))):
        row = " ".join(str(v) for v in raw.iloc[i].values)
        if "Question ID" in row or "প্রশ্ন আইডি" in row:
            return i
    raise ValueError("header row with 'Question ID' not found")


def _canonical_columns(header: list[str]) -> dict[int, str]:
    """Map column position -> canonical key, using the first occurrence only."""
    mapping: dict[int, str] = {}
    used = set()
    for pos, name in enumerate(header):
        name = str(name).strip()
        if not name or name.lower() == "nan":
            continue
        key = None
        m = re.fullmatch(r"([কখগঘ])\s*(Taxonomy Level)?", name)
        if m:
            slot = {v: k for k, v in SLOT_BN.items()}[m.group(1)]
            key = f"label_{slot}" if m.group(2) else f"q_{slot}"
        else:
            for k, pats in META_KEYS.items():
                if any(p in name for p in pats):
                    key = k
                    break
        if key and key not in used:
            mapping[pos] = key
            used.add(key)
    return mapping


def _clean_cell(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    s = str(v).strip()
    return "" if s.lower() == "nan" else s


def _sequential_repair(cells: list[str]) -> tuple[dict, dict]:
    """Pair every label-like cell with the last text cell before it.

    Used for rows whose cells drifted (e.g. ``q1, C1 – Remember, rationale1,
    q2, C2 – Understand, ...``). Slots are assigned in reading order.
    """
    qs, ls = {}, {}
    pending: list[str] = []
    slot_iter = iter(SLOTS)
    for c in cells:
        if not c:
            continue
        if is_label_like(c):
            if pending:
                slot = next(slot_iter, None)
                if slot is None:
                    break
                qs[slot], ls[slot] = pending[-1], c
            pending = []
        else:
            pending.append(c)
    return qs, ls


def load_workbook(path: Path) -> tuple[list[RawCreativeQuestion], list[dict]]:
    """Return (records, sheet_summaries)."""
    xl = pd.ExcelFile(path)
    records: list[RawCreativeQuestion] = []
    summaries = []
    for sheet in xl.sheet_names:
        code = subject_code_for_sheet(sheet)
        raw = xl.parse(sheet, header=None, dtype=object)
        h = _find_header_row(raw)
        header = [str(v) for v in raw.iloc[h].values]
        colmap = _canonical_columns(header)
        stim_pos = next(p for p, k in colmap.items() if k == "stimulus")
        body = raw.iloc[h + 1 :]
        n_rows = n_empty = n_repaired = 0
        for ridx, row in body.iterrows():
            vals = [_clean_cell(v) for v in row.values]
            data = {k: vals[p] for p, k in colmap.items()}
            if not any(data.get(f"q_{s}") for s in SLOTS) and not data.get("stimulus"):
                n_empty += 1
                continue
            n_rows += 1
            questions = {s: data.get(f"q_{s}", "") for s in SLOTS}
            labels = {s: data.get(f"label_{s}", "") for s in SLOTS}
            issues: list[str] = []
            repaired = False
            # Shifted-row detection: a label column holding text while a question
            # column holds a label code.
            label_cols_bad = any(l and not is_label_like(l) for l in labels.values())
            q_cols_have_labels = any(is_label_like(q) for q in questions.values())
            if label_cols_bad and q_cols_have_labels:
                qs, ls = _sequential_repair(vals[stim_pos + 1 :])
                if qs:
                    questions = {s: qs.get(s, "") for s in SLOTS}
                    labels = {s: ls.get(s, "") for s in SLOTS}
                    repaired = True
                    n_repaired += 1
                    issues.append("row_shift_repaired")
            # Trailing unmapped cells: notes / duplicated labels.
            mapped = set(colmap)
            extra = [vals[p] for p in range(len(vals)) if p not in mapped and vals[p]]
            notes = " | ".join(e for e in extra if not is_label_like(e))
            if any(is_label_like(e) for e in extra):
                issues.append("stray_label_cell_ignored")
            meta = {k: data.get(k, "") for k in META_KEYS if k != "stimulus"}
            records.append(
                RawCreativeQuestion(
                    sheet=sheet, subject_code=code, row_index=int(ridx) + 1, meta=meta,
                    stimulus=data.get("stimulus", ""), questions=questions, raw_labels=labels,
                    notes=notes, repaired=repaired, issues=issues,
                )
            )
        summaries.append({
            "sheet": sheet, "subject_code": code, "header_row": h + 1, "n_columns_raw": raw.shape[1],
            "n_columns_mapped": len(colmap), "n_records": n_rows, "n_empty_rows": n_empty,
            "n_rows_repaired": n_repaired,
        })
    return records, summaries
