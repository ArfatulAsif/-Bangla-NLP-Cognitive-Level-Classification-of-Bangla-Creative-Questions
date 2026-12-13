# m10 — BanglaBERT + BiLSTM-attention hybrid

A transformer encoder with a recurrent attention head, combining the two strongest families from the
literature.

## Literature basis

Hybrid *transformer + recurrent* heads have been proposed for Bloom classification to combine contextual
embeddings with sequence-level pooling: Banujan et al. (2023) combined BERT with an LSTM (88.7 % on 15,000
examination items, ahead of LSTM-GloVe and ANN-TF-IDF), and Hossain et al. (2025) found an attention-based
concatenated LSTM to be the best model for Bangla questions. This model tests whether such a head adds
anything on top of BanglaBERT's [CLS] vector.

## Working procedure

```
input ─► BanglaBERT ─► all token states H ─► BiLSTM (256×2) ─► additive attention pool ─┐
                         └────────────────────────── h[CLS] ───────────────────────────┴─► concat ─► MLP ─► C1..C4
```

1. Same normalisation and cross-encoder input as [m06](../m06_banglabert/).
2. **Head.** All final-layer token states go through a 1-layer BiLSTM (256 units/direction, packed by the
   attention mask); the outputs are pooled by additive attention and concatenated with the [CLS] state;
   dropout 0.2 → Linear(1280, 256) → GELU → dropout → Linear(256, 4).
3. **Discriminative learning rates.** Encoder 3e-5, randomly initialised head **5e-4** (the LSTM needs a much
   larger step size than the pre-trained layers). Otherwise identical to m06 (AdamW, 10 % warm-up, 4 epochs,
   fp16, early stopping on validation macro-F1).

## Settings evaluated

`q` and `sq_slot`, combined model; per-subject results come from evaluating it on each subject's test items
(subject-specific training is reported for BanglaBERT and SAGT).

## How to run

```bash
python -m modeling.m10_banglabert_bilstm_hybrid.train
```

Full report: [`report/REPORT.md`](report/REPORT.md).

<!-- AUTO-RESULTS:START -->
## Results (auto-generated)

Full training & testing report: [`report/REPORT.md`](report/REPORT.md)

| setting | accuracy | macro_f1 [95% CI] | qwk | noncanonical_accuracy |
|---|---|---|---|---|
| q | 0.9394 | 0.9390 [0.930, 0.948] | 0.9717 | 0.6068 |
| sq_slot | 0.9734 | 0.9734 [0.967, 0.979] | 0.9875 | 0.4701 |

Per-subject macro-F1 (combined model):

| subject | q | sq_slot |
|---|---|---|
| BGS | 0.8572 | 0.8988 |
| BAN | 0.9774 | 0.9970 |
| BUS | 0.9363 | 0.9785 |
| CIV | 0.9314 | 0.9820 |
| HOM | 0.8769 | 1.0000 |
| AGR | 0.8927 | 1.0000 |
| ISL | 0.8979 | 1.0000 |
| ALL | 0.9390 | 0.9734 |

![settings](report/figures/settings_macro_f1.png)

![per-subject](report/figures/per_subject_macro_f1.png)
<!-- AUTO-RESULTS:END -->
