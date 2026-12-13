# m02 — TF-IDF + linear SVM

The classical, strong sparse baseline for Bloom question classification.

## Literature basis

Yahya & Osman (2011) classified 272 English e-learning questions into Bloom's six levels with a linear-kernel
SVM over weighted terms (87.4 % accuracy, but only 39.3 % macro-F1 — a warning that accuracy alone hides
weak minority-class performance). Osman & Yahya (2016) extended the feature set with syntactic features. A
linear SVM over TF-IDF remains the standard sparse baseline in Bloom classification.

## Working procedure

1. **Text analysis** (`preprocessing/tokenizer.py`): Bangla word tokenisation, a *cue-preserving* stop-word
   list (interrogatives such as কী/কেন and directives such as ব্যাখ্যা/মূল্যায়ন are **kept** because they
   carry the cognitive cue), and light suffix stripping (-এর, -কে, -গুলো, -টি …).
2. **Feature blocks** (`modeling/common/classical.py`, `SparseFeatureBuilder`):
   * question word 1–2-gram TF-IDF (sublinear tf) and character 2–5-gram TF-IDF (`char_wb`, robust to
     inflection and spelling variants);
   * if the setting includes the stimulus: a separate word TF-IDF block for the stimulus and three
     question–stimulus overlap features (overlap ratio, Jaccard, shared-word count);
   * if the setting includes the slot: a 4-dimensional one-hot.
3. **Classifier.** `LinearSVC` with balanced class weights, one-vs-rest. The regularisation strength
   C ∈ {0.03, 0.1, 0.3, 1, 3} is chosen on the validation macro-F1.
4. **Probabilities.** The selected SVM is wrapped in sigmoid calibration (`CalibratedClassifierCV`, 3-fold on
   the training split) so log-loss and expected calibration error are meaningful.

## Settings evaluated

`q`, `q_slot`, `sq`, `sq_slot`; scopes combined, per subject (combined model and subject-specific models),
and leave-one-subject-out.

## How to run

```bash
python -m modeling.m02_tfidf_linear_svm.train
```

About 2 minutes on CPU for all settings and scopes. Full training/testing report:
[`report/REPORT.md`](report/REPORT.md).

<!-- AUTO-RESULTS:START -->
## Results (auto-generated)

Full training & testing report: [`report/REPORT.md`](report/REPORT.md)

| setting | accuracy | macro_f1 [95% CI] | qwk | noncanonical_accuracy |
|---|---|---|---|---|
| q | 0.9203 | 0.9195 [0.910, 0.929] | 0.9589 | 0.4274 |
| q_slot | 0.9673 | 0.9673 [0.960, 0.974] | 0.9854 | 0.2393 |
| sq | 0.9242 | 0.9235 [0.914, 0.932] | 0.9620 | 0.3932 |
| sq_slot | 0.9683 | 0.9682 [0.961, 0.975] | 0.9858 | 0.2308 |

Per-subject macro-F1 (combined model):

| subject | q | q_slot | sq | sq_slot |
|---|---|---|---|---|
| BGS | 0.8548 | 0.8841 | 0.8433 | 0.8896 |
| BAN | 0.9638 | 0.9977 | 0.9631 | 0.9977 |
| BUS | 0.9004 | 0.9621 | 0.9185 | 0.9622 |
| CIV | 0.9036 | 0.9955 | 0.9128 | 0.9955 |
| HOM | 0.7558 | 1.0000 | 0.8556 | 1.0000 |
| AGR | 0.7715 | 1.0000 | 0.8143 | 1.0000 |
| ISL | 0.9414 | 1.0000 | 0.9415 | 1.0000 |
| ALL | 0.9195 | 0.9673 | 0.9235 | 0.9682 |

![settings](report/figures/settings_macro_f1.png)

![per-subject](report/figures/per_subject_macro_f1.png)
<!-- AUTO-RESULTS:END -->
