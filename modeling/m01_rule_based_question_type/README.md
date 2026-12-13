# m01 — Rule-based question-type classifier

A transparent, training-free baseline that encodes the textbook *Bloom action-verb* mapping for Bangla. It
answers the question **“how far do the question-type words alone (কে?, কেন?, ব্যাখ্যা করো …) and the slot
get us?”**, and provides the lower bound every learned model must beat.

## Literature basis

Rule-based Bloom classification with keyword/action-verb tables and POS patterns is the oldest approach in the
field (Haris & Omar 2012; Jayakodi et al. 2015). It is interpretable but brittle: the same verb can signal
different levels depending on context (“explain” can be C2 or C3). We reproduce this family for Bangla so its
limits can be measured on the same split as the learned models.

## Working procedure

1. **Cue extraction** (`preprocessing/question_cues.py`). Each question is scanned with NFC-normalised regular
   expressions for
   * an **interrogative** (কী, কে, কোন, কত, কখন, কোথায়, কেন, কীভাবে, বলতে কী বোঝ, কাকে বলে) and
   * a **directive verb** (উল্লেখ কর, ব্যাখ্যা কর, বর্ণনা কর, নির্ণয় কর, বিশ্লেষণ কর, মূল্যায়ন কর,
     তুমি কি একমত, যুক্তি দাও …), plus
   * an explicit **reference to the stimulus** (উদ্দীপক, উল্লিখিত, বর্ণিত, জনাব …).

   The question type is the last directive if there is one, otherwise the interrogative.
2. **Slot-blind rule (`q`).** The question type is mapped to the level that Bloom verb tables assign to it
   (e.g. কী/কে → C1, ব্যাখ্যা কর → C2, নির্ণয় কর → C3, মূল্যায়ন কর → C4). An identification/explanation
   question that is anchored to the stimulus is promoted to C3 (applying knowledge to a new situation).
3. **Slot-aware rule (`q_slot`).** Start from the NCTB template level of the slot (ক→C1, খ→C2, গ→C3, ঘ→C4)
   and override it only for strong cues: a খ item with a pure recall cue → C1; a গ item that does not
   mention the stimulus → C2.
4. **Slot prior (`slot`).** The template level alone, used as the structural baseline.
5. **Probabilities.** P(true level | rule output) is estimated on the training split with Laplace smoothing,
   so log-loss, calibration and bootstrap CIs are computed exactly as for learned models.

## Settings evaluated

`slot`, `q`, `q_slot` — the rules never look at the stimulus. Scopes: combined, per subject, leave-one-subject-out.

## Hyper-parameters

None learned except the smoothed 4×4 table P(y | rule); Laplace α = 1.

## How to run

```bash
python -m modeling.m01_rule_based_question_type.train
```

Runs in a few seconds on CPU. The full training and testing report is written to
[`report/REPORT.md`](report/REPORT.md).

<!-- AUTO-RESULTS:START -->
## Results (auto-generated)

Full training & testing report: [`report/REPORT.md`](report/REPORT.md)

| setting | accuracy | macro_f1 [95% CI] | qwk | noncanonical_accuracy |
|---|---|---|---|---|
| slot | 0.9621 | 0.9621 [0.955, 0.969] | 0.9834 | 0.0000 |
| q | 0.8650 | 0.8601 [0.848, 0.873] | 0.9255 | 0.3419 |
| q_slot | 0.9155 | 0.9139 [0.904, 0.923] | 0.9651 | 0.3846 |

Per-subject macro-F1 (combined model):

| subject | slot | q | q_slot |
|---|---|---|---|
| BGS | 0.8626 | 0.7987 | 0.8209 |
| BAN | 0.9977 | 0.8811 | 0.9601 |
| BUS | 0.9597 | 0.8762 | 0.8996 |
| CIV | 0.9955 | 0.8947 | 0.9408 |
| HOM | 1.0000 | 0.6929 | 0.7179 |
| AGR | 1.0000 | 0.7260 | 0.7611 |
| ISL | 1.0000 | 0.8201 | 0.8433 |
| ALL | 0.9621 | 0.8601 | 0.9139 |

![settings](report/figures/settings_macro_f1.png)

![per-subject](report/figures/per_subject_macro_f1.png)
<!-- AUTO-RESULTS:END -->
