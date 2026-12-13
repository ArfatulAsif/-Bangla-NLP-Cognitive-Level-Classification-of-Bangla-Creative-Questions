# m07 — Bangla-BERT-base (fine-tuned)

A second monolingual Bangla encoder, pre-trained with the original BERT masked-language-model objective.

## Literature basis

`sagorsarker/bangla-bert-base` (Sarker, 2020) is a BERT-base model pre-trained on Bangla OSCAR and Bangla
Wikipedia, and one of the most widely used Bangla encoders. Ghosh & Senapati (2021) used it for technical-domain
classification of 53,574 Bangla texts (84.05 % accuracy, ahead of Bengali ELECTRA, mBERT and Indic-BERT),
which makes it the natural comparison point for BanglaBERT (ELECTRA objective, larger and cleaner corpus).

## Working procedure

Identical to [m06](../m06_banglabert/) — same normalisation, cross-encoder input
`[CLS] ক) question [SEP] stimulus [SEP]`, first-token MLP head, AdamW 3e-5 with 10 % warm-up and linear decay,
4 epochs, fp16, early stopping on validation macro-F1 — except:

* stimulus pairs may use up to **320 tokens**, because the WordPiece vocabulary segments Bangla into more
  pieces than BanglaBERT's;
* its tokenizer strips the vowel sign **ৌ** (U+09CC), so ~6 % of questions keep an `[UNK]` even after
  normalisation (documented in `preprocessing/report/PREPROCESSING_REPORT.md`). This is a property of the
  released vocabulary, not of our pipeline.

## Settings evaluated

`q` and `sq_slot`, combined model; per-subject results come from evaluating it on each subject's test items
(subject-specific training is reported for BanglaBERT and SAGT).

## How to run

```bash
python -m modeling.m07_bangla_bert_base.train
```

Full report: [`report/REPORT.md`](report/REPORT.md).

<!-- AUTO-RESULTS:START -->
## Results (auto-generated)

Full training & testing report: [`report/REPORT.md`](report/REPORT.md)

| setting | accuracy | macro_f1 [95% CI] | qwk | noncanonical_accuracy |
|---|---|---|---|---|
| q | 0.9239 | 0.9231 [0.913, 0.933] | 0.9617 | 0.3675 |
| sq_slot | 0.9673 | 0.9672 [0.960, 0.974] | 0.9851 | 0.3932 |

Per-subject macro-F1 (combined model):

| subject | q | sq_slot |
|---|---|---|
| BGS | 0.8458 | 0.8854 |
| BAN | 0.9691 | 0.9977 |
| BUS | 0.9058 | 0.9621 |
| CIV | 0.9084 | 0.9909 |
| HOM | 0.8274 | 0.9749 |
| AGR | 0.8143 | 0.9641 |
| ISL | 0.9264 | 1.0000 |
| ALL | 0.9231 | 0.9672 |

![settings](report/figures/settings_macro_f1.png)

![per-subject](report/figures/per_subject_macro_f1.png)
<!-- AUTO-RESULTS:END -->
