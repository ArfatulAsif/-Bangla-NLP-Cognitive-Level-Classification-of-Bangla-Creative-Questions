# m11 — SAGT: Stimulus-Aware Gated Transformer (proposed)

A BanglaBERT-based classifier designed for the structure of Srijonshil (creative) questions: it reads the
sub-question and its উদ্দীপক **separately**, lets the question look into the stimulus, and admits the stimulus
evidence through an explicit, inspectable **gate**. Besides predicting the level, it measures *how much each
prediction relied on the stimulus*, which is the quantity behind the research question “does the cognitive
level depend on the stimulus?”.

## Motivation

A cross-encoder (m06) concatenates question and stimulus into one sequence. It can use the stimulus, but it
cannot say how much it did, and a long stimulus can crowd out the short question (median 9 vs 49 words). SAGT
makes three changes:

1. **Separate encoding.** The question keeps its own full representation; the stimulus never truncates it.
2. **Question-to-stimulus cross-attention.** The question tokens query the stimulus tokens, mirroring how a
   student answering a গ (application) question locates the relevant part of the scenario.
3. **A scalar stimulus gate g ∈ (0, 1)** decides how much of that stimulus evidence enters the final
   representation. g is a per-item, model-internal measure of stimulus reliance used in
   `analysis/stimulus_effect/`.

In addition, the **ordinal structure** of Bloom levels (C1 < C2 < C3 < C4) is built into the loss.

## Architecture

```
 question  "ক) <প্রশ্ন>"  ─► BanglaBERT ─► H_q ──────────────┬──────────────► q = H_q[CLS]
                                                            │ Q
 উদ্দীপক   "<scenario>"   ─► BanglaBERT ─► H_s ──► K,V ─► MultiHeadCrossAttn (8 heads)
           (shared weights)                                 │
                                                            ▼
                                         c = LayerNorm(mean over question tokens of A)
                                         g = σ( MLP([q ; c ; q⊙c ; |q−c|]) )        ← stimulus gate
                                         z = LayerNorm(q + g·c) + slot_embedding
                                         ŷ = softmax(MLP(z))        → C1 … C4
```

* Encoder: `csebuetnlp/banglabert`, **shared** between question and stimulus (one set of weights, two passes).
* Question ≤ 96 tokens, stimulus ≤ 192 tokens.
* Gate MLP: Linear(4·768, 384) → GELU → Linear(384, 1) → sigmoid. The interaction features
  [q; c; q⊙c; |q−c|] follow natural-language-inference matching models (Conneau et al. 2017).
* Slot: written as text in the question (`ক) …`) **and** added as a learned slot embedding (initialised at zero,
  so the model starts without a slot bias).

## Training objective

L = CE(ŷ, y) + λ · EMD²(ŷ, y), λ = 0.5

EMD² is the squared Earth Mover's Distance between the predicted and true cumulative level distributions
(Hou et al. 2016). It penalises a C1↔C4 confusion more than a C3↔C4 confusion, which plain cross-entropy does
not.

Optimisation: AdamW, encoder lr 3e-5, new layers (cross-attention, gate, slot embedding, classifier) lr 1e-4,
weight decay 0.01, 10 % linear warm-up then linear decay, batch 16, 4 epochs, fp16, gradient clipping 1.0,
early stopping on validation macro-F1 (patience 2) with best-epoch restoration.

## Gate analysis

After training, `train.py` loads the `sq_slot` checkpoint and writes **§5 Stimulus-gate analysis** to
`report/REPORT.md`:

* the distribution of g on the test set by slot, by level, and for canonical vs non-canonical items;
* g for questions that explicitly refer to the stimulus vs those that do not;
* the correlation between g and question–stimulus word overlap;
* examples of the stimulus tokens each question attends to most (head-averaged cross-attention).

**What it found.** The gate converged to a slot switch: open (mean g = 0.996) for every ঘ item and shut
(mean g < 0.004) for every ক, খ and গ item, whatever the true level. গ questions cite the stimulus as often as
ঘ questions (75.6 % vs 75.8 %) yet keep a shut gate, and the gate's correlation with word overlap (r = 0.217)
equals that of the ঘ-slot indicator alone. Consistently, no stimulus edit (removal, swap, truncation)
changes a single SAGT prediction (`analysis/stimulus_effect`, §6). SAGT matches the best transformers in
macro-F1 (0.971) but does not improve template-breaking accuracy (47 %): with a gate free to admit the
stimulus, the training signal did not reward admitting it.

## Settings evaluated

`sq`, `sq_slot` (combined); `sq_slot` per subject. SAGT needs a stimulus, so it has no question-only setting;
its placebo variants (`shufs_q`, `shufs_q_slot`) are supported for ablations.

## How to run

```bash
python -m modeling.m11_stimulus_aware_gated_transformer.train
python -m modeling.m11_stimulus_aware_gated_transformer.train --gate-only   # redo only the gate analysis
```

About 2× the cost of the m06 cross-encoder, since the encoder runs twice per item. Full training/testing report:
[`report/REPORT.md`](report/REPORT.md).

<!-- AUTO-RESULTS:START -->
## Results (auto-generated)

Full training & testing report: [`report/REPORT.md`](report/REPORT.md)

| setting | accuracy | macro_f1 [95% CI] | qwk | noncanonical_accuracy |
|---|---|---|---|---|
| sq | 0.9381 | 0.9377 [0.928, 0.946] | 0.9702 | 0.4957 |
| sq_slot | 0.9709 | 0.9707 [0.964, 0.977] | 0.9869 | 0.4701 |

Per-subject macro-F1 (combined model):

| subject | sq | sq_slot |
|---|---|---|
| BGS | 0.8632 | 0.8870 |
| BAN | 0.9729 | 0.9977 |
| BUS | 0.9417 | 0.9734 |
| CIV | 0.9128 | 0.9910 |
| HOM | 0.8746 | 1.0000 |
| AGR | 0.8927 | 0.9641 |
| ISL | 0.9120 | 0.9853 |
| ALL | 0.9377 | 0.9707 |

![settings](report/figures/settings_macro_f1.png)

![per-subject](report/figures/per_subject_macro_f1.png)
<!-- AUTO-RESULTS:END -->
