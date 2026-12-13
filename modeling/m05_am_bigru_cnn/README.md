# m05 — AM-BiGRU-CNN

An attention-modulated recurrent-convolutional network for Bloom question classification.

## Literature basis

Cheng et al. (2021) proposed **AM-BiGRU-CNN** to evaluate learners' cognitive level from 9,167 Chinese MOOC
discussion posts on Bloom's six levels: skip-gram word2vec, attention at the word-embedding layer, a BiGRU
for sequential context and a multi-kernel CNN for local n-gram patterns. It reached 84.21 % accuracy
(83.87 % macro-F1), ahead of a fine-tuned BERT (76.41 %) and CNN/GRU/BiGRU baselines.

## Working procedure

```
tokens ─► word2vec eₜ ─► word attention  e'ₜ = σ(wᵀ tanh(W eₜ)) · eₜ
       ─► BiGRU (128×2) ─► Conv1d k=2,3,4 (100 filters each) ─► ReLU ─► max-pool ─► concat ─► dropout ─► Linear ─► C1..C4
```

1. **Input**: a single token sequence. In stimulus settings the question and stimulus are concatenated with a
   `<sep>` token (`pair_mode="concat"`), as in the original single-sequence architecture; slot settings prepend
   a slot token.
2. **Embeddings**: the shared 200-d skip-gram word2vec trained on the training split (see m04).
3. **Word-level attention** re-weights each embedding by a learned sigmoid gate before any context is
   computed, which lets the model amplify cue words (কেন, ব্যাখ্যা, মূল্যায়ন …).
4. **BiGRU** (128 units/direction) produces contextual states; **three convolution banks** (kernel 2, 3, 4,
   100 filters each) extract n-gram features from them; global max-pooling and concatenation give a 300-d
   vector.
5. **Training**: same optimiser and early-stopping schedule as m04 (AdamW 1e-3, batch 64, ≤ 20 epochs,
   patience 3 on validation macro-F1).

## Settings evaluated

`q`, `q_slot`, `sq`, `sq_slot` (combined); `q`, `sq_slot` per subject (≥ 300 training items); `q` LOSO.

## How to run

```bash
python -m modeling.m05_am_bigru_cnn.train
```

Full report: [`report/REPORT.md`](report/REPORT.md).

<!-- AUTO-RESULTS:START -->
## Results (auto-generated)

Full training & testing report: [`report/REPORT.md`](report/REPORT.md)

| setting | accuracy | macro_f1 [95% CI] | qwk | noncanonical_accuracy |
|---|---|---|---|---|
| q | 0.9278 | 0.9271 [0.918, 0.937] | 0.9641 | 0.4530 |
| q_slot | 0.9686 | 0.9685 [0.962, 0.975] | 0.9860 | 0.3846 |
| sq | 0.9187 | 0.9179 [0.908, 0.928] | 0.9605 | 0.4444 |
| sq_slot | 0.9686 | 0.9685 [0.962, 0.974] | 0.9860 | 0.3761 |

Per-subject macro-F1 (combined model):

| subject | q | q_slot | sq | sq_slot |
|---|---|---|---|---|
| BGS | 0.8631 | 0.8942 | 0.8518 | 0.8964 |
| BAN | 0.9729 | 0.9977 | 0.9638 | 0.9970 |
| BUS | 0.9078 | 0.9607 | 0.9011 | 0.9608 |
| CIV | 0.9128 | 1.0000 | 0.8897 | 0.9910 |
| HOM | 0.7279 | 0.9749 | 0.7191 | 0.9749 |
| AGR | 0.8564 | 1.0000 | 0.7457 | 0.9641 |
| ISL | 0.8966 | 0.9558 | 0.9411 | 1.0000 |
| ALL | 0.9271 | 0.9685 | 0.9179 | 0.9685 |

![settings](report/figures/settings_macro_f1.png)

![per-subject](report/figures/per_subject_macro_f1.png)
<!-- AUTO-RESULTS:END -->
