# m06 — BanglaBERT (fine-tuned cross-encoder)

The state-of-the-art monolingual Bangla encoder, fine-tuned as a sequence-pair classifier. It is also the
workhorse of the stimulus-effect study (input ablations, counterfactual interventions, Integrated Gradients).

## Literature basis

* **BanglaBERT** (Bhattacharjee et al., NAACL Findings 2022): an ELECTRA-base discriminator pre-trained on the
  27.5 GB *Bangla2B+* corpus (2.18 B tokens). It scores 77.09 on the Bangla Language Understanding Benchmark
  (BLUB), matching XLM-R-large with about a quarter of the compute, and is the strongest base-size Bangla
  encoder.
* In Bloom classification, transformer results are mixed: an LSTM+BERT hybrid gave 88.7 % on 15,000
  examination items (Banujan et al. 2023), whereas logistic regression with verb-weighted TF-IDF beat a
  fine-tuned RoBERTa (87.1 % vs 82.9 %) on 1,693 items (Gani et al. 2024). Whether a SOTA Bangla encoder
  helps on Srijonshil questions is therefore an open empirical question (proposal RQ2).

## Working procedure

```
[CLS] ক) <question>  [SEP] <উদ্দীপক …>  [SEP]   ──►  BanglaBERT (12 layers, 768-d)  ──►  h[CLS] ──► MLP head ─► C1..C4
      └─ slot as text ┘       └─ stimulus (segment B) ┘
```

1. **Normalisation.** The same Bangla normaliser as preprocessing (NFC, nukta-letter unification, invisible
   characters, punctuation, digits). Without it ~51 % of questions contained `[UNK]` tokens for BanglaBERT;
   after it, 0 % (`preprocessing/report/PREPROCESSING_REPORT.md`).
2. **Input construction** per setting:
   * `q` → `[CLS] question [SEP]`;
   * `q_slot` → `[CLS] ক) question [SEP]` (slot written as the Bangla letter used in the exam paper);
   * `sq` / `sq_slot` → question as segment A, **stimulus as segment B**, `truncation="only_second"`
     (the question is never cut; the stimulus is truncated to fit 256 tokens — the median stimulus is 49
     words, so truncation is rare).
3. **Model.** `AutoModel` encoder + first-token classification head: dropout 0.1 → Linear(768,768) → GELU → dropout → Linear(768,4).
4. **Training.** AdamW (lr 3e-5, weight decay 0.01), linear warm-up over 10 % of steps then linear decay,
   4 epochs, batch 32 (single text) / 16 (pairs), fp16 mixed precision, gradient clipping 1.0, early stopping
   on validation macro-F1 (patience 2) with restoration of the best epoch. Dynamic padding with
   length-grouped batches.
5. **Inference.** Softmax probabilities; checkpoints for `q`, `sq` and `sq_slot` are saved to
   `$BLOOM_ARTIFACTS_DIR/checkpoints/m06_banglabert/<setting>/` and used by `inference/predict.py` and
   `analysis/stimulus_effect/`.

All hyper-parameters are defined once in [`config.py`](config.py), shared with the stimulus-effect ablation so
that cached runs are reused and every comparison uses identical training.

## Settings evaluated

`q`, `q_slot`, `sq`, `sq_slot` (combined); `sq_slot` per subject (subject-specific models for subjects with
≥ 1,000 training items); `q` leave-one-subject-out. The ablation study adds seeds 43/44 and the
`s_slot` / placebo settings (see `analysis/stimulus_effect/`).

## How to run

```bash
python -m modeling.m06_banglabert.train                       # everything (~2 h on an RTX 3050)
python -m modeling.m06_banglabert.train --settings sq_slot --scopes combined
```

Full training/testing report: [`report/REPORT.md`](report/REPORT.md).

<!-- AUTO-RESULTS:START -->
## Results (auto-generated)

Full training & testing report: [`report/REPORT.md`](report/REPORT.md)

| setting | accuracy | macro_f1 [95% CI] | qwk | noncanonical_accuracy |
|---|---|---|---|---|
| q | 0.9398 | 0.9393 [0.930, 0.948] | 0.9708 | 0.5214 |
| q_slot | 0.9709 | 0.9708 [0.964, 0.977] | 0.9869 | 0.5128 |
| sq | 0.9456 | 0.9452 [0.936, 0.953] | 0.9738 | 0.5556 |
| sq_slot | 0.9725 | 0.9724 [0.967, 0.978] | 0.9875 | 0.5726 |

Per-subject macro-F1 (combined model):

| subject | q | q_slot | sq | sq_slot |
|---|---|---|---|---|
| BGS | 0.8728 | 0.9079 | 0.8693 | 0.9026 |
| BAN | 0.9729 | 0.9977 | 0.9789 | 0.9977 |
| BUS | 0.9338 | 0.9668 | 0.9423 | 0.9706 |
| CIV | 0.9314 | 0.9729 | 0.9317 | 0.9864 |
| HOM | 0.9246 | 1.0000 | 0.9495 | 0.9749 |
| AGR | 0.8912 | 0.9284 | 0.8557 | 1.0000 |
| ISL | 0.8974 | 0.9705 | 0.9554 | 0.9705 |
| ALL | 0.9393 | 0.9708 | 0.9452 | 0.9724 |

![settings](report/figures/settings_macro_f1.png)

![per-subject](report/figures/per_subject_macro_f1.png)
<!-- AUTO-RESULTS:END -->
