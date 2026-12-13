"""End-to-end preprocessing pipeline.

    python -m preprocessing.pipeline            # full run
    python -m preprocessing.pipeline --no-unk   # skip the tokenizer UNK audit (offline)

Stages
------
1. Load workbook (all subject tabs), detect headers, canonicalise columns,
   repair shifted rows                                  -> excel_loader
2. Text cleaning + Unicode normalisation                 -> cleaning / text_normalizer
3. Metadata canonicalisation (class, year, source type)  -> cleaning
4. Label verification (C1-C4 parsing, audit)             -> label_normalizer
5. Exact de-duplication + near-duplicate stimulus groups -> dedup
6. Explode to one row per sub-question (long format)
7. Label-consistency audit (identical text, different label)
8. Linguistic / cue features                             -> features
9. Leakage-safe stratified split (70/15/15 by stimulus group) -> splitter
10. Write processed data, audits and the preprocessing report (with figures)
"""
from __future__ import annotations

import argparse
import time
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocessing.cleaning import (clean_question, clean_stimulus, normalize_class, normalize_sub_subject,
                                    normalize_year, source_type)
from preprocessing.dedup import drop_exact_duplicates, label_conflicts, near_duplicate_groups
from preprocessing.excel_loader import load_workbook
from preprocessing.features import add_features
from preprocessing.label_normalizer import parse_label
from preprocessing.splitter import assign_splits, cv_folds
from preprocessing.text_normalizer import DEFAULT_NORMALIZER, normalize
from utils import paths
from utils.constants import LABEL2ID, SLOT_BN, SLOT_CANONICAL_LABEL, SLOTS, SUBJECT_NAME, SUBJECT_ORDER
from utils.io import get_logger, md_table, save_json
from utils.plot_style import CATEGORICAL, GRAY, HIGHLIGHT, TEXT_2, savefig

log = get_logger("preprocessing")


def build_creative_questions(records) -> tuple[pd.DataFrame, list[dict]]:
    rows, label_audit = [], []
    for r in records:
        qid = f"{r.subject_code}-{r.meta.get('question_id') or r.row_index}"
        row = {
            "qid": qid, "sheet": r.sheet, "subject_code": r.subject_code,
            "subject": SUBJECT_NAME[r.subject_code],
            "sub_subject": normalize_sub_subject(r.meta.get("subject", ""), r.subject_code, SUBJECT_NAME[r.subject_code]),
            "class_level": normalize_class(r.meta.get("class", "")),
            "chapter": normalize(r.meta.get("chapter", "")),
            "topic": normalize(r.meta.get("topic", "")),
            "source": normalize(r.meta.get("source", "")),
            "source_type": source_type(r.meta.get("source", "")),
            "year": normalize_year(r.meta.get("year", "")),
            "stimulus_raw": r.stimulus,
            "stimulus": clean_stimulus(r.stimulus),
            "annotator_note": normalize(r.notes),
            "row_repaired": r.repaired,
            "issues": ";".join(r.issues),
        }
        for s in SLOTS:
            raw_q = r.questions.get(s, "")
            row[f"q_{s}_raw"] = raw_q
            row[f"q_{s}"] = clean_question(raw_q)
            lab, note = parse_label(r.raw_labels.get(s, ""))
            row[f"label_{s}"] = lab
            row[f"label_{s}_raw"] = r.raw_labels.get(s, "")
            if raw_q or r.raw_labels.get(s, ""):
                label_audit.append({"qid": qid, "slot": s, "raw_label": r.raw_labels.get(s, ""), "label": lab,
                                    "note": note, "has_question": bool(raw_q.strip())})
        rows.append(row)
    return pd.DataFrame(rows), label_audit


def explode(cq: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keep_meta = ["qid", "group_id", "sheet", "subject_code", "subject", "sub_subject", "class_level", "chapter",
                 "topic", "source", "source_type", "year", "stimulus", "split"]
    out, dropped = [], []
    for _, r in cq.iterrows():
        for i, s in enumerate(SLOTS):
            q, lab = r[f"q_{s}"], r[f"label_{s}"]
            base = {k: r[k] for k in keep_meta if k in r}
            if not q or not lab:
                if q or lab or r[f"label_{s}_raw"]:
                    dropped.append({**base, "slot": s, "question": q, "raw_label": r[f"label_{s}_raw"],
                                    "reason": "missing_question" if not q else "missing_or_invalid_label"})
                continue
            out.append({**base, "item_id": f"{r['qid']}_{s}", "slot": s, "slot_bn": SLOT_BN[s], "slot_idx": i,
                        "question": q, "label": lab, "label_id": LABEL2ID[lab],
                        "canonical_label": SLOT_CANONICAL_LABEL[s],
                        "is_canonical": int(lab == SLOT_CANONICAL_LABEL[s]),
                        "level_shift": LABEL2ID[lab] - LABEL2ID[SLOT_CANONICAL_LABEL[s]]})
    return pd.DataFrame(out), pd.DataFrame(dropped)


def unk_audit(cq_raw: pd.DataFrame, sq: pd.DataFrame) -> pd.DataFrame | None:
    """[UNK] rate of each tokenizer on raw vs normalised text."""
    try:
        import os
        os.environ.setdefault("USE_TF", "0")
        from transformers import AutoTokenizer
    except Exception as e:  # pragma: no cover
        log.info(f"UNK audit skipped ({e})")
        return None
    raw_q = [x for s in SLOTS for x in cq_raw[f"q_{s}_raw"] if x]
    rows = []
    for name in ["csebuetnlp/banglabert", "sagorsarker/bangla-bert-base", "google/muril-base-cased", "xlm-roberta-base"]:
        try:
            tok = AutoTokenizer.from_pretrained(name)
        except Exception as e:
            log.info(f"  tokenizer {name} unavailable: {e}")
            continue
        for field, texts in [("question (raw)", raw_q), ("question (normalised)", sq["question"].tolist()),
                             ("stimulus (raw)", cq_raw["stimulus_raw"].tolist()),
                             ("stimulus (normalised)", cq_raw["stimulus"].tolist())]:
            texts = [t for t in texts if t]
            ids = tok(texts, add_special_tokens=False)["input_ids"]
            n_tok = sum(len(i) for i in ids)
            n_unk = sum(i.count(tok.unk_token_id) for i in ids)
            rows.append({"tokenizer": name, "field": field, "texts_with_unk_%": 100 * np.mean([tok.unk_token_id in i for i in ids]),
                         "unk_token_%": 100 * n_unk / max(1, n_tok), "mean_tokens": n_tok / max(1, len(ids))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- report
def write_report(ctx: dict) -> None:
    out = paths.ensure_dir(paths.PREPROCESSING_REPORT_DIR)
    figs = paths.ensure_dir(out / "figures")

    # 1) record funnel
    funnel = ctx["funnel"]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    names, vals = list(funnel.keys()), list(funnel.values())
    ax.barh(names[::-1], vals[::-1], color=HIGHLIGHT, height=0.55)
    for i, v in enumerate(vals[::-1]):
        ax.text(v, i, f"  {v:,}", va="center", fontsize=9, color=TEXT_2)
    ax.set_title("Preprocessing funnel (sub-question units)")
    ax.set_xlabel("count")
    ax.grid(axis="y", visible=False)
    savefig(fig, figs / "funnel.png")

    # 2) label audit
    la = ctx["label_audit"]
    notes = la["note"].str.replace(r"\(.*\)", "", regex=True).value_counts()
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.barh(notes.index[::-1], notes.values[::-1], color=[HIGHLIGHT if n.startswith("ok") else CATEGORICAL[1] for n in notes.index[::-1]], height=0.55)
    ax.set_xscale("log")
    for i, v in enumerate(notes.values[::-1]):
        ax.text(v, i, f"  {v:,}", va="center", fontsize=9, color=TEXT_2)
    ax.set_title("Label verification outcome per annotated cell (log scale)")
    ax.grid(axis="y", visible=False)
    savefig(fig, figs / "label_audit.png")

    # 3) UNK audit
    unk = ctx["unk"]
    if unk is not None and len(unk):
        piv = unk.pivot(index="tokenizer", columns="field", values="texts_with_unk_%")
        cols = ["question (raw)", "question (normalised)", "stimulus (raw)", "stimulus (normalised)"]
        piv = piv[[c for c in cols if c in piv.columns]]
        fig, ax = plt.subplots(figsize=(8, 3.4))
        x = np.arange(len(piv.index))
        w = 0.2
        colors = [CATEGORICAL[1], CATEGORICAL[0], "#f9b48f", "#84b9f3"]
        for j, c in enumerate(piv.columns):
            ax.bar(x + (j - 1.5) * w, piv[c].values, width=w - 0.02, color=colors[j], label=c)
        ax.set_xticks(x)
        ax.set_xticklabels([t.split("/")[-1] for t in piv.index])
        ax.set_ylabel("% texts containing [UNK]")
        ax.set_title("Tokenizer coverage before vs after Bangla normalisation")
        ax.legend(ncol=2, loc="upper right")
        ax.grid(axis="x", visible=False)
        savefig(fig, figs / "unk_before_after.png")

    # 4) normalisation step activity
    st = pd.Series(ctx["norm_stats"]).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ax.barh(st.index, st.values, color=HIGHLIGHT, height=0.55)
    for i, v in enumerate(st.values):
        ax.text(v, i, f"  {v:,}", va="center", fontsize=9, color=TEXT_2)
    ax.set_title("Texts changed by each normalisation step")
    ax.grid(axis="y", visible=False)
    savefig(fig, figs / "normalisation_steps.png")

    # 5) length distributions
    sq = ctx["sq"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3))
    axes[0].hist(sq["q_n_words"], bins=40, color=HIGHLIGHT)
    axes[0].set_title("Sub-question length (words)")
    stim = sq.drop_duplicates("qid")["s_n_words"]
    axes[1].hist(stim, bins=40, color=HIGHLIGHT)
    axes[1].set_title("Stimulus length (words)")
    for a in axes:
        a.grid(axis="x", visible=False)
    savefig(fig, figs / "length_distributions.png")

    c = ctx["conflict_stats"]
    sp = sq.groupby(["split", "subject_code"]).size().unstack(0).reindex(SUBJECT_ORDER).fillna(0).astype(int)
    sp["total"] = sp.sum(axis=1)
    sp.loc["ALL"] = sp.sum()
    notes_md = md_table(notes.rename_axis("outcome").reset_index(name="cells"))
    unk_md = ("![unk](figures/unk_before_after.png)\n\n" + md_table(unk, ".2f")) if unk is not None else "_UNK audit skipped._"
    lab_split = (sq.groupby("split")["label"].value_counts(normalize=True).unstack().mul(100))
    md = f"""# Preprocessing Report

_Generated by `python -m preprocessing.pipeline` on {time.strftime('%Y-%m-%d %H:%M')}._

## 1. Pipeline overview

| # | Stage | Module | What it does |
|---|---|---|---|
| 1 | Load | `excel_loader.py` | Reads every subject tab, detects the 2-row bilingual header, maps columns to canonical keys, drops {ctx['n_dup_cols']} empty duplicated columns, repairs shifted rows |
| 2 | Clean | `cleaning.py` | Strips slot markers (`ক.`, `(খ)`), score marks, Excel-swallowed apostrophes, HTML/URLs |
| 3 | Normalise | `text_normalizer.py` | NFC (decomposes `য় ড় ঢ়` to base+nukta), removes zero-width chars, unifies quotes/dashes/dari, unifies digits to Bangla, collapses whitespace |
| 4 | Tokenise | `tokenizer.py` | Regex word tokeniser, sentence splitter, **cue-preserving** stop-words, light suffix stemmer |
| 5 | Verify labels | `label_normalizer.py` | Parses `C1`/`C1 – Remember` etc.; code is authoritative; mismatches & invalid cells logged |
| 6 | De-duplicate | `dedup.py` | Exact duplicates removed; near-duplicate stimuli (char-TF-IDF cosine ≥ {ctx['threshold']}) grouped |
| 7 | Features | `features.py`, `question_cues.py` | Question-type cues, stimulus-reference flags, stimulus/overlap features |
| 8 | Split | `splitter.py` | StratifiedGroupKFold by stimulus group, stratified by subject × non-canonical flag → 70/15/15 |

![funnel](figures/funnel.png)

## 2. Record accounting

{md_table(pd.DataFrame(ctx['sheet_summaries']))}

* Creative questions loaded: **{ctx['n_cq_loaded']:,}**; exact duplicates removed: **{ctx['n_exact_dups']:,}**; kept: **{ctx['n_cq']:,}**.
* Sub-questions kept: **{len(sq):,}**; dropped (missing text or invalid label): **{ctx['n_dropped_items']:,}** (see `dataset/processed/audit/dropped_subquestions.csv`).
* Rows repaired by sequential re-alignment: **{ctx['n_repaired']}**.
* Near-duplicate stimulus groups with >1 member: **{ctx['n_multi_groups']:,}** (covering {ctx['n_in_multi_groups']:,} creative questions).

## 3. Label verification

![labels](figures/label_audit.png)

{notes_md}

Code/name mismatches (e.g. `C3 – Analyze`) keep the **code** because the code column is what annotators selected and the name is free text; all are listed in `dataset/processed/audit/label_audit.csv`.

## 4. Unicode normalisation and tokenizer coverage

![steps](figures/normalisation_steps.png)

{unk_md}

The dominant source of `[UNK]` for BanglaBERT is the precomposed nukta letters (`য়` U+09DF, `ড়` U+09DC, `ঢ়` U+09DD) and typographic quotes/dashes; after NFC + punctuation normalisation coverage is essentially complete.

## 5. Label-consistency audit (annotation noise)

* Unique sub-question texts: {c['n_unique_questions']:,}; texts occurring more than once: {c['n_repeated_questions']:,}.
* Texts occurring more than once **with conflicting labels**: **{c['n_conflicting_questions']:,}** (covering {c['n_items_in_conflicting_questions']:,} items).
* Empirical accuracy ceiling for *any* classifier that sees only the question text: **{100*c['text_only_accuracy_ceiling']:.2f}%**; seeing (slot, question text): **{100*c['slot_text_accuracy_ceiling']:.2f}%**.

Top conflicting texts are in `dataset/processed/audit/label_conflicts.csv`.

## 6. Split

{md_table(sp.reset_index().rename(columns={'subject_code': 'subject'}), '.0f')}

Label distribution (%) per split:

{md_table(lab_split.reset_index(), '.2f')}

![lengths](figures/length_distributions.png)
"""
    (out / "PREPROCESSING_REPORT.md").write_text(md, encoding="utf-8")


def run(threshold: float = 0.85, seed: int = 42, do_unk: bool = True) -> pd.DataFrame:
    t0 = time.time()
    for d in (paths.PROCESSED_DIR, paths.SPLITS_DIR, paths.AUDIT_DIR):
        paths.ensure_dir(d)

    log.info(f"Loading {paths.rel(paths.RAW_XLSX)}")
    records, sheet_summaries = load_workbook(paths.RAW_XLSX)
    raw_cells = sum(1 for r in records for s in SLOTS if r.questions.get(s))
    n_dup_cols = sum(s["n_columns_raw"] - s["n_columns_mapped"] for s in sheet_summaries)

    cq, label_audit = build_creative_questions(records)
    la = pd.DataFrame(label_audit)
    la.to_csv(paths.AUDIT_DIR / "label_audit.csv", index=False, encoding="utf-8")
    n_cq_loaded = len(cq)

    cq, exact_dups = drop_exact_duplicates(cq)
    exact_dups.to_csv(paths.AUDIT_DIR / "exact_duplicates_removed.csv", index=False, encoding="utf-8")
    log.info(f"{n_cq_loaded} creative questions loaded, {len(exact_dups)} exact duplicates removed")

    groups, pairs = near_duplicate_groups(cq["stimulus"].tolist(), threshold=threshold)
    cq["group_id"] = [f"G{g:05d}" for g in groups]
    pairs.assign(qid_i=cq["qid"].values[pairs["i"]] if len(pairs) else [],
                 qid_j=cq["qid"].values[pairs["j"]] if len(pairs) else []).to_csv(
        paths.AUDIT_DIR / "near_duplicate_stimulus_pairs.csv", index=False, encoding="utf-8")
    gsize = cq["group_id"].map(cq["group_id"].value_counts())

    def has_nc(r):
        return any(r[f"label_{s}"] and r[f"label_{s}"] != SLOT_CANONICAL_LABEL[s] for s in SLOTS)

    cq["has_noncanonical"] = cq.apply(has_nc, axis=1)
    cq["split"] = assign_splits(cq, seed=seed)
    cq["cv_fold"] = cv_folds(cq, seed=seed)

    sq, dropped = explode(cq)
    sq = sq.merge(cq[["qid", "cv_fold"]], on="qid", how="left")
    dropped.to_csv(paths.AUDIT_DIR / "dropped_subquestions.csv", index=False, encoding="utf-8")
    conflicts, cstats = label_conflicts(sq)
    # ceiling when the slot is also known
    maj = sq.groupby(["slot", "question"])["label"].agg(lambda s: s.value_counts().iloc[0])
    cstats["slot_text_accuracy_ceiling"] = float(maj.sum() / len(sq))
    conflicts.to_csv(paths.AUDIT_DIR / "label_conflicts.csv", index=False, encoding="utf-8")

    sq = add_features(sq)
    sq.to_csv(paths.SUBQUESTIONS_CSV, index=False, encoding="utf-8")
    cq.drop(columns=[c for c in cq.columns if c.endswith("_raw") and c != "stimulus_raw"]).to_csv(
        paths.CREATIVE_QUESTIONS_CSV, index=False, encoding="utf-8")
    for split in ("train", "val", "test"):
        sq[sq["split"] == split].to_csv(paths.SPLITS_DIR / f"{split}.csv", index=False, encoding="utf-8")

    unk = unk_audit(cq, sq) if do_unk else None
    if unk is not None:
        unk.to_csv(paths.AUDIT_DIR / "tokenizer_unk_audit.csv", index=False, encoding="utf-8")

    funnel = {
        "sub-questions with text (raw)": raw_cells,
        "after exact de-duplication": int(sum(1 for _, r in cq.iterrows() for s in SLOTS if r[f"q_{s}"])),
        "with a valid C1-C4 label (final)": len(sq),
    }
    summary = {
        "n_creative_questions": len(cq), "n_subquestions": len(sq), "n_exact_duplicates_removed": len(exact_dups),
        "n_dropped_subquestions": len(dropped), "label_counts": sq["label"].value_counts().to_dict(),
        "split_counts": sq["split"].value_counts().to_dict(), "noncanonical_rate": float(1 - sq["is_canonical"].mean()),
        "label_conflicts": cstats, "near_dup_threshold": threshold, "seed": seed,
        "normalisation_step_counts": dict(DEFAULT_NORMALIZER.stats),
    }
    save_json(summary, paths.PROCESSED_DIR / "summary.json")
    write_report({
        "funnel": funnel, "label_audit": la, "unk": unk, "norm_stats": dict(DEFAULT_NORMALIZER.stats), "sq": sq,
        "sheet_summaries": sheet_summaries, "n_dup_cols": n_dup_cols, "threshold": threshold,
        "n_cq_loaded": n_cq_loaded, "n_exact_dups": len(exact_dups), "n_cq": len(cq), "n_dropped_items": len(dropped),
        "n_repaired": int(cq["row_repaired"].sum()), "n_multi_groups": int((cq["group_id"].value_counts() > 1).sum()),
        "n_in_multi_groups": int((gsize > 1).sum()), "conflict_stats": cstats,
    })
    log.info(f"Done in {time.time() - t0:.1f}s -> {paths.rel(paths.SUBQUESTIONS_CSV)} ({len(sq)} sub-questions)")
    log.info(f"Label counts: {Counter(sq['label'])}; non-canonical rate {summary['noncanonical_rate']:.3%}")
    return sq


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threshold", type=float, default=0.85, help="near-duplicate stimulus cosine threshold")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-unk", action="store_true", help="skip tokenizer [UNK] audit (needs HF downloads)")
    a = ap.parse_args()
    run(a.threshold, a.seed, not a.no_unk)


if __name__ == "__main__":
    main()
