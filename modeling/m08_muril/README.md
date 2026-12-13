# m08 — MuRIL (fine-tuned)

A multilingual encoder specialised for Indian languages, including Bangla.

## Literature basis

**MuRIL** (Khanuja et al., 2021) is a BERT-base model pre-trained on 17 Indian languages (Bangla included)
with both monolingual text and translated / transliterated parallel data, and outperforms mBERT on the Indian
languages of the XTREME benchmark. Including it tests whether Indic multilingual pre-training can match a
Bangla-only encoder on this task.

## Working procedure

Same cross-encoder recipe as [m06](../m06_banglabert/) (normalisation, `[CLS] ক) question [SEP] stimulus [SEP]`,
first-token MLP head, AdamW 3e-5, 10 % warm-up, 4 epochs, fp16, early stopping on validation macro-F1), with one
change for the 4 GB GPU:

* **frozen word-embedding matrix.** MuRIL's 197k-token vocabulary makes the embedding matrix ~150 M
  parameters; freezing it removes its AdamW state (~1.2 GB) while all 12 transformer layers and the head are
  still fine-tuned. The cost of this choice is visible in the comparison with the fully fine-tuned
  monolingual encoders.

## Settings evaluated

`q` and `sq_slot`, combined model; per-subject results come from evaluating it on each subject's test items
(subject-specific training is reported for BanglaBERT and SAGT).

## How to run

```bash
python -m modeling.m08_muril.train
```

Full report: [`report/REPORT.md`](report/REPORT.md).

<!-- AUTO-RESULTS:START -->
## Results (auto-generated)

Full training & testing report: [`report/REPORT.md`](report/REPORT.md)

| setting | accuracy | macro_f1 [95% CI] | qwk | noncanonical_accuracy |
|---|---|---|---|---|
| q | 0.9349 | 0.9345 [0.925, 0.943] | 0.9688 | 0.3248 |
| sq_slot | 0.9712 | 0.9712 [0.965, 0.977] | 0.9870 | 0.5299 |

Per-subject macro-F1 (combined model):

| subject | q | sq_slot |
|---|---|---|
| BGS | 0.8567 | 0.8927 |
| BAN | 0.9714 | 0.9977 |
| BUS | 0.9291 | 0.9722 |
| CIV | 0.9267 | 0.9909 |
| HOM | 0.9260 | 1.0000 |
| AGR | 0.8561 | 0.9641 |
| ISL | 0.9411 | 0.9705 |
| ALL | 0.9345 | 0.9712 |

![settings](report/figures/settings_macro_f1.png)

![per-subject](report/figures/per_subject_macro_f1.png)
<!-- AUTO-RESULTS:END -->
