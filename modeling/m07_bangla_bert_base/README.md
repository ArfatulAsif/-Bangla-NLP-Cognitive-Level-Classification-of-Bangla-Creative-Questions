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
<!-- AUTO-RESULTS:END -->
