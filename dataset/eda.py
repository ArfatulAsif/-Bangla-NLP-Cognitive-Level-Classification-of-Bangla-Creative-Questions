"""Exploratory data analysis of the processed Srijonshil dataset.

    python -m dataset.eda

Writes dataset/report/DATASET_REPORT.md and figures (combined + per subject).
"""
from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from preprocessing.question_cues import GLOSS
from utils import paths
from utils.constants import CLASS_ORDER, LABELS, SLOT_CANONICAL_LABEL, SLOT_DISPLAY, SLOTS, SUBJECT_NAME, SUBJECT_ORDER
from utils.io import get_logger, md_table, save_json
from utils.plot_style import HIGHLIGHT, LEVEL_COLORS, SEQ_CMAP, SUBJECT_COLORS, TEXT, TEXT_2, savefig

log = get_logger("eda")


def stacked_level_bars(ax, frac: pd.DataFrame, title: str):
    """100% horizontal stacked bars, ordinal level colours, 2px surface gaps."""
    left = np.zeros(len(frac))
    for lab in LABELS:
        v = frac[lab].values if lab in frac else np.zeros(len(frac))
        ax.barh(frac.index, v, left=left, color=LEVEL_COLORS[lab], height=0.62, label=lab,
                edgecolor="white", linewidth=1.5)
        for i, (l, w) in enumerate(zip(left, v)):
            if w >= 7:
                ax.text(l + w / 2, i, f"{w:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if lab in ("C3", "C4", "C2") else TEXT)
        left += v
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.set_xlabel("% of sub-questions")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.32))


def heat(ax, mat: pd.DataFrame, title: str, fmt: str = "{:.0f}", cmap=SEQ_CMAP, vmax=None):
    im = ax.imshow(mat.values, cmap=cmap, aspect="auto", vmin=0, vmax=vmax or mat.values.max())
    ax.set_xticks(range(mat.shape[1]))
    ax.set_xticklabels(mat.columns)
    ax.set_yticks(range(mat.shape[0]))
    ax.set_yticklabels(mat.index)
    ax.grid(False)
    vmax_ = vmax or mat.values.max()
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=8,
                    color="white" if v > 0.55 * vmax_ else TEXT)
    ax.set_title(title)
    return im


def run():
    sq = pd.read_csv(paths.SUBQUESTIONS_CSV)
    out = paths.ensure_dir(paths.DATASET_REPORT_DIR)
    figs = paths.ensure_dir(out / "figures")
    subj = [s for s in SUBJECT_ORDER if s in set(sq["subject_code"])]
    cq = sq.drop_duplicates("qid")

    # --- overview table
    ov = sq.groupby("subject_code").agg(creative_questions=("qid", "nunique"), sub_questions=("item_id", "size"),
                                        classes=("class_level", lambda s: ", ".join(c for c in CLASS_ORDER if c in set(s))),
                                        chapters=("chapter", "nunique"),
                                        noncanonical_pct=("is_canonical", lambda s: 100 * (1 - s.mean())))
    ov = ov.reindex(subj)
    ov.insert(0, "subject", [SUBJECT_NAME[s] for s in ov.index])
    tot = pd.DataFrame([{"subject": "ALL", "creative_questions": sq["qid"].nunique(), "sub_questions": len(sq),
                         "classes": ", ".join(c for c in CLASS_ORDER if c in set(sq["class_level"])),
                         "chapters": sq.groupby("subject_code")["chapter"].nunique().sum(),
                         "noncanonical_pct": 100 * (1 - sq["is_canonical"].mean())}], index=["ALL"])
    ov = pd.concat([ov, tot])

    # 1. size per subject
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    counts = sq["subject_code"].value_counts().reindex(subj)
    ax.bar(counts.index, counts.values, color=[SUBJECT_COLORS[s] for s in counts.index], width=0.6)
    for i, v in enumerate(counts.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9, color=TEXT_2)
    ax.set_ylabel("sub-questions")
    ax.set_title("Dataset size per subject (sub-questions)")
    ax.grid(axis="x", visible=False)
    savefig(fig, figs / "subject_sizes.png")

    # 2. label distribution per subject
    frac = pd.crosstab(sq["subject_code"], sq["label"], normalize="index").mul(100).reindex(subj)
    frac.loc["ALL"] = sq["label"].value_counts(normalize=True).mul(100)
    fig, ax = plt.subplots(figsize=(8, 4))
    stacked_level_bars(ax, frac[LABELS].fillna(0), "Bloom level distribution per subject")
    savefig(fig, figs / "label_distribution_by_subject.png")

    # 3. slot x label (combined) and non-canonical rate subject x slot
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.3]})
    ct = pd.crosstab(sq["slot"], sq["label"]).reindex(SLOTS)[LABELS]
    ct.index = [SLOT_DISPLAY[s] for s in ct.index]
    heat(axes[0], ct, "Slot x label (counts, all subjects)", "{:,.0f}")
    nc = sq.assign(nc=1 - sq["is_canonical"]).pivot_table(index="subject_code", columns="slot", values="nc", aggfunc="mean").reindex(subj)[SLOTS] * 100
    nc.columns = [SLOT_DISPLAY[s] for s in nc.columns]
    heat(axes[1], nc, "Non-canonical label rate (%) by subject x slot", "{:.1f}", vmax=max(10, nc.values.max()))
    savefig(fig, figs / "slot_label_structure.png")

    # 4. class level x subject
    cl = pd.crosstab(cq["subject_code"], cq["class_level"]).reindex(subj)
    cl = cl[[c for c in CLASS_ORDER if c in cl.columns]]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    heat(ax, cl, "Creative questions by subject x class level", "{:,.0f}")
    savefig(fig, figs / "class_by_subject.png")

    # 5. source types
    st = pd.crosstab(cq["subject_code"], cq["source_type"], normalize="index").mul(100).reindex(subj)
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    heat(ax, st, "Source type mix per subject (% of creative questions)", "{:.0f}", vmax=100)
    savefig(fig, figs / "source_types.png")

    # 6. lengths
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    data = [sq.loc[sq["label"] == l, "q_n_words"].values for l in LABELS]
    bp = axes[0].boxplot(data, labels=LABELS, patch_artist=True, showfliers=False, widths=0.5)
    for patch, l in zip(bp["boxes"], LABELS):
        patch.set_facecolor(LEVEL_COLORS[l]); patch.set_edgecolor(LEVEL_COLORS[l])
    for m in bp["medians"]:
        m.set_color("white")
    axes[0].set_title("Question length (words) by Bloom level")
    data = [cq.loc[cq["subject_code"] == s, "s_n_words"].values for s in subj]
    bp = axes[1].boxplot(data, labels=subj, patch_artist=True, showfliers=False, widths=0.5)
    for patch, s in zip(bp["boxes"], subj):
        patch.set_facecolor(SUBJECT_COLORS[s]); patch.set_edgecolor(SUBJECT_COLORS[s])
    for m in bp["medians"]:
        m.set_color("white")
    axes[1].set_title("Stimulus length (words) by subject")
    for a in axes:
        a.grid(axis="x", visible=False)
    savefig(fig, figs / "lengths.png")

    # 7. question type vs level (row %)
    qt = pd.crosstab(sq["q_type"], sq["label"])
    qt = qt[qt.sum(1) >= 20]
    order = qt.sum(1).sort_values(ascending=False).index
    qtn = qt.div(qt.sum(1), axis=0).mul(100).loc[order]
    qtn.index = [f"{GLOSS.get(k, k)}  (n={qt.loc[k].sum():,})" for k in order]
    fig, ax = plt.subplots(figsize=(7.5, 8))
    heat(ax, qtn, "Question-type cue -> Bloom level (row %)", "{:.0f}", vmax=100)
    savefig(fig, figs / "question_type_vs_level.png")

    # 8. stimulus reference by slot
    sr = sq.groupby("slot")["q_refers_stimulus"].mean().reindex(SLOTS) * 100
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.bar([SLOT_DISPLAY[s] for s in SLOTS], sr.values, color=HIGHLIGHT, width=0.55)
    for i, v in enumerate(sr.values):
        ax.text(i, v, f"{v:.0f}%", ha="center", va="bottom", fontsize=9, color=TEXT_2)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% questions")
    ax.set_title("Sub-questions that explicitly refer to the stimulus")
    ax.grid(axis="x", visible=False)
    savefig(fig, figs / "stimulus_reference_by_slot.png")

    # per-subject tables
    per_subject_md = []
    for s in subj:
        d = sq[sq["subject_code"] == s]
        t = pd.crosstab(d["slot"], d["label"]).reindex(SLOTS).reindex(columns=LABELS).fillna(0).astype(int)
        t.index = [SLOT_DISPLAY[x] for x in t.index]
        subs = ", ".join(f"{k} ({v})" for k, v in d.drop_duplicates("qid")["sub_subject"].value_counts().items())
        per_subject_md.append(
            f"### {SUBJECT_NAME[s]} (`{s}`)\n\n* creative questions: {d['qid'].nunique():,}; sub-questions: {len(d):,}; "
            f"non-canonical: {100*(1-d['is_canonical'].mean()):.2f}%\n* sub-subjects: {subs}\n\n{md_table(t.reset_index().rename(columns={'index':'slot'}), '.0f')}\n")

    examples = []
    for slot, lab in [("kha", "C1"), ("ga", "C2"), ("ga", "C3")]:
        ex = sq[(sq["slot"] == slot) & (sq["label"] == lab)].sample(3, random_state=1)
        for _, r in ex.iterrows():
            examples.append({"slot": slot, "label": lab, "subject": r["subject_code"], "question": r["question"][:120]})

    stats = {
        "creative_questions": int(sq["qid"].nunique()), "sub_questions": int(len(sq)),
        "label_counts": sq["label"].value_counts().to_dict(),
        "noncanonical_rate": float(1 - sq["is_canonical"].mean()),
        "slot_prior_accuracy": float(sq["is_canonical"].mean()),
        "median_question_words": float(sq["q_n_words"].median()), "median_stimulus_words": float(cq["s_n_words"].median()),
    }
    save_json(stats, out / "dataset_stats.json")

    md = f"""# Dataset Report - Bangla Srijonshil Bloom-level dataset

_Generated by `python -m dataset.eda` on {time.strftime('%Y-%m-%d %H:%M')}._

## 1. Overview

{md_table(ov.reset_index(drop=True), '.2f')}

* **{stats['creative_questions']:,} creative questions** (stimulus + 4 sub-questions) -> **{stats['sub_questions']:,} labelled sub-questions**.
* Median sub-question length {stats['median_question_words']:.0f} words; median stimulus length {stats['median_stimulus_words']:.0f} words.
* **Structural prior:** predicting the NCTB default level of each slot (ক→C1, খ→C2, গ→C3, ঘ→C4) is correct for
  **{100*stats['slot_prior_accuracy']:.2f}%** of sub-questions. The remaining {100*stats['noncanonical_rate']:.2f}% *non-canonical* items
  (mainly খ→C1 and গ→C2) are where the cognitive level genuinely departs from the template, and are reported separately in every model report.

![sizes](figures/subject_sizes.png)

## 2. Label distribution

![labels](figures/label_distribution_by_subject.png)

## 3. Slot structure and where labels deviate from the template

![slot](figures/slot_label_structure.png)

## 4. Class levels and sources

![class](figures/class_by_subject.png)

![source](figures/source_types.png)

## 5. Lengths

![lengths](figures/lengths.png)

## 6. Question form (question type) and level

Each sub-question is mapped to an interpretable question-type cue (`preprocessing/question_cues.py`). The figure shows
that some cues are nearly deterministic (e.g. *what is called* → C1, *do you agree* → C4) while the most frequent cue,
*explain* (ব্যাখ্যা করো), is split between C2 and C3 - the level then depends on what the explanation is anchored to
(textbook concept vs the stimulus scenario). This is analysed in depth in `analysis/stimulus_effect`.

![qtype](figures/question_type_vs_level.png)

![stimref](figures/stimulus_reference_by_slot.png)

### Examples of non-canonical items

{md_table(pd.DataFrame(examples))}

## 7. Per-subject breakdown

{chr(10).join(per_subject_md)}
"""
    (out / "DATASET_REPORT.md").write_text(md, encoding="utf-8")
    log.info(f"wrote {paths.rel(out / 'DATASET_REPORT.md')}")


if __name__ == "__main__":
    run()
