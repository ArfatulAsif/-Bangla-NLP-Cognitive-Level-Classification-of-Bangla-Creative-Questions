# m04 — Concatenated BiLSTM + attention

The strongest recurrent model reported for **Bangla** Bloom classification.

## Literature basis

Hossain et al. (2025) classified 20,888 domain-specific Bangla computer-science questions; a *concatenated*
LSTM with an attention mechanism was their best model (82.0 % accuracy), ahead of an encoder–decoder network
(78.0 %), XGBoost (68.0 %) and KNN (53.0 %). It is the closest prior work in language and task, so we
reproduce its architecture with a bidirectional encoder per input.

## Working procedure

```
question tokens ──► word2vec ──► BiLSTM ──► additive attention ──┐
                                                                 ├─► concat ─► MLP ─► softmax (C1..C4)
stimulus tokens ──► word2vec ──► BiLSTM ──► additive attention ──┘   (stimulus branch only in s* settings)
```

1. **Tokenisation** with the project's Bangla word tokenizer; vocabulary = training-split tokens with
   frequency ≥ 2 (+ `<pad>`, `<unk>`, `<sep>` and four slot tokens `<slot_ka>` … `<slot_gha>` that are prepended to
   the question in slot settings).
2. **Embeddings**: 200-d **skip-gram word2vec** (window 5, 10 negative samples, 15 epochs) trained on the
   training split's questions and stimuli only (no test leakage), cached by a hash of the training data;
   fine-tuned with the network.
3. **Two branches**: the question (≤ 48 tokens) and the stimulus (≤ 180 tokens) are each encoded by their own
   1-layer BiLSTM (128 units per direction, packed sequences) and pooled by additive attention
   (Bahdanau-style: αₜ = softmax(vᵀ tanh(W hₜ))).
4. **Concatenation + classifier**: pooled vectors → dropout 0.3 → Linear(·,128) → ReLU → dropout → Linear(128,4).
5. **Training**: AdamW (lr 1e-3), batch 64, linear warm-up (5 %) and decay, gradient clipping 5.0, up to 20
   epochs with early stopping on validation macro-F1 (patience 3); the best epoch is restored.

## Settings evaluated

`q`, `q_slot`, `sq`, `sq_slot` (combined); `q`, `sq_slot` per subject (subjects with ≥ 300 training items);
`q` leave-one-subject-out.

## How to run

```bash
python -m modeling.m04_bilstm_attention.train
```

GPU recommended (~1–2 min per setting on an RTX 3050). Full report: [`report/REPORT.md`](report/REPORT.md).

<!-- AUTO-RESULTS:START -->
<!-- AUTO-RESULTS:END -->
