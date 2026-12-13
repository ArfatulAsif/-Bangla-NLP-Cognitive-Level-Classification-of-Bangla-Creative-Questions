# m03 — Bloom-verb-weighted TF-IDF + logistic regression

A classical model whose term weighting emphasises the words that express the cognitive demand.

## Literature basis

Gani et al. (2024) introduced **ETFPOS-IDF**, a TF-IDF variant that up-weights verbs found by a POS tagger, and
obtained their best result (87.1 % accuracy) with logistic regression — ahead of fine-tuned RoBERTa on the
same data. The key idea is that Bloom levels are signalled by action verbs. No reliable offline Bangla POS
tagger exists, so we implement the same idea with the curated Bangla Bloom-cue lexicon.

## Working procedure

1. **Base features**: the same question/stimulus/slot TF-IDF blocks as [m02](../m02_tfidf_linear_svm/).
2. **Cue weighting** (`cue_boost`): every TF-IDF column whose term occurs inside a matched Bloom-cue span
   (কী, কেন, কীভাবে, ব্যাখ্যা, বর্ণনা, নির্ণয়, বিশ্লেষণ, মূল্যায়ন, একমত, যুক্তি …) is multiplied by a boost
   factor β, mirroring the verb weighting of ETFPOS-IDF.
3. **Explicit cue features**: one-hot encodings of the interrogative, the directive, the combined
   question type and whether the question refers to the stimulus.
4. **Classifier**: multinomial logistic regression (L2, lbfgs, balanced class weights, up to 3,000 iterations).
   C ∈ {0.3, 1, 3, 10, 30} × β ∈ {1, 2, 3} is grid-searched on validation macro-F1; β = 1 reduces to plain
   TF-IDF + LR, so the grid also measures whether the verb weighting helps.
5. Logistic regression is natively probabilistic, so no extra calibration is needed.

## Settings evaluated

`q`, `q_slot`, `sq`, `sq_slot`; scopes combined, per subject, leave-one-subject-out.

## How to run

```bash
python -m modeling.m03_bloom_verb_weighted_logreg.train
```

Full training/testing report: [`report/REPORT.md`](report/REPORT.md).

<!-- AUTO-RESULTS:START -->
## Results (auto-generated)

Full training & testing report: [`report/REPORT.md`](report/REPORT.md)

| setting | accuracy | macro_f1 [95% CI] | qwk | noncanonical_accuracy |
|---|---|---|---|---|
| q | 0.9226 | 0.9218 [0.912, 0.932] | 0.9560 | 0.4530 |
| q_slot | 0.9686 | 0.9685 [0.962, 0.975] | 0.9860 | 0.3761 |
| sq | 0.9297 | 0.9293 [0.920, 0.938] | 0.9596 | 0.4103 |
| sq_slot | 0.9699 | 0.9698 [0.963, 0.976] | 0.9865 | 0.3248 |

Per-subject macro-F1 (combined model):

| subject | q | q_slot | sq | sq_slot |
|---|---|---|---|---|
| BGS | 0.8579 | 0.8921 | 0.8480 | 0.8931 |
| BAN | 0.9676 | 0.9977 | 0.9676 | 0.9977 |
| BUS | 0.9007 | 0.9632 | 0.9228 | 0.9672 |
| CIV | 0.8994 | 0.9909 | 0.9223 | 0.9909 |
| HOM | 0.7883 | 1.0000 | 0.8982 | 1.0000 |
| AGR | 0.7694 | 1.0000 | 0.8927 | 1.0000 |
| ISL | 0.9415 | 0.9705 | 0.9272 | 0.9853 |
| ALL | 0.9218 | 0.9685 | 0.9293 | 0.9698 |

![settings](report/figures/settings_macro_f1.png)

![per-subject](report/figures/per_subject_macro_f1.png)
<!-- AUTO-RESULTS:END -->
