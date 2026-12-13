# Stimulus-effect study — does the cognitive level depend on the উদ্দীপক?

This package answers two research questions:

* **RQ4.** Does the Bloom level of a sub-question depend on its উদ্দীপক (stimulus), and by how much — or only
  on the question type (কে?, কেন?, ব্যাখ্যা করো …)?
* **RQ5.** How do changes in the উদ্দীপক drive changes in the cognitive level?

**Result:** [`report/STIMULUS_EFFECT_REPORT.md`](report/STIMULUS_EFFECT_REPORT.md) (figures in `report/figures/`,
all numbers in `report/tables/`).

## Why seven methods

A naive comparison (“model with stimulus” vs “model without”) cannot answer these questions on its own:

* the slot template (ক→C1 … ঘ→C4) already predicts 96 % of labels, so any effect is confined to a small subset
  and must be measured with care;
* a model can use the stimulus for reasons that have nothing to do with cognitive demand (e.g. to recognise
  the subject, whose labelling conventions differ);
* “depends on” has an observational meaning (do labels co-vary with stimulus properties?) and an
  interventional meaning (does changing the stimulus change the level?).

The study therefore triangulates:

| # | script | method | question it answers |
|---|---|---|---|
| 1 | `question_form_analysis.py` | held-out mutual information I(X;Y) per factor (slot, question type, interrogative, directive, explicit stimulus reference, subject, class, source) with cluster-bootstrap CIs | how much of the level does each factor determine on its own? |
| 2 | `information_decomposition.py` | **V-usable information** (Xu et al. 2020) for all 32 subsets of {slot, question form, question wording, stimulus, metadata} with logistic regression, **Shapley** attribution, conditional V-information, pointwise V-information per item | what is the *unique* share of the stimulus once slot and question are known? |
| 3 | `transformer_ablation.py` | BanglaBERT fine-tuning on `q / q_slot / sq / sq_slot` plus a **placebo** (`shufs_q_slot`: stimulus of another creative question of the same subject); `--full` adds seeds 43/44 and the `s_slot` / `shufs_q` controls | does a SOTA encoder gain from the stimulus, and from the *matching* stimulus specifically? |
| 4 | `stimulus_properties.py` (matched pairs) | **natural experiment**: near-identical questions under different stimuli; logistic model of label disagreement on stimulus dissimilarity and same-subject | do human labels change when only the stimulus changes? |
| 5 | `stimulus_properties.py` (GLM) | binomial GLM of P(template level) in খ and গ on stimulus properties, overlap and subject, **cluster-robust** SEs | which stimulus properties are associated with level shifts? |
| 6 | `counterfactual_stimulus.py` | **interventions** on trained models: remove / swap (same or other subject) / truncate 75-50-25 % / de-anchor the stimulus; flip rate, expected-level shift, JS divergence, transition matrices | how do edits of the stimulus move predicted levels? |
| 7 | `attribution.py` (+ SAGT gate) | **Integrated Gradients** shares on slot / question / stimulus tokens; the learned stimulus gate of SAGT | where do the models look? |

`report.py` merges everything into the integrated report and writes the answers from the numbers, so the text
stays correct after re-runs.

## Run

```bash
python -m analysis.stimulus_effect.run_all              # all seven + report (GPU needed for 3, 6, 7)
python -m analysis.stimulus_effect.run_all --cpu-only   # 1, 2, 4, 5 + report
python -m analysis.stimulus_effect.report               # rebuild the report only
```

Methods 3, 6 and 7 need the BanglaBERT checkpoints written by `python -m modeling.m06_banglabert.train`
(and SAGT's for its counterfactuals); the ablation reuses m06's four cached runs and trains only the placebo
(about 40 minutes on an RTX 3050; `--full` adds 13 runs, about 5–6 hours).

<!-- AUTO-RESULTS:START -->
## Results (auto-generated)

Full report with all tables and figures: [`report/STIMULUS_EFFECT_REPORT.md`](report/STIMULUS_EFFECT_REPORT.md).

**Answer (Q1).** The cognitive level is determined almost entirely by *what the question asks* — the slot in the creative-question template and the question-type cue (কী / কে → C1, বলতে কী বোঝ → C2, উদ্দীপকের … ব্যাখ্যা করো → C3, মূল্যায়ন করো / তুমি কি একমত → C4). Once the slot and the question are known, the stimulus content adds 0.38% of the label entropy — a **negligible** effect. Even in slot গ, where items do depart from the template (C2 instead of C3), neither the question type (4.9% of the remaining entropy) nor an explicit reference to the scenario (3.0%) explains the departure; the subject explains 32.3%. The residual variation is a subject-specific annotation convention (most visibly in Bangladesh & Global Studies and Business), not an effect of the stimulus.

**Answer (Q2).** Editing the stimulus of a trained model changes between 0.0% and 7.7% of its predictions; removing the stimulus shifts predictions in no consistent direction (the sign differs between models). The changes are concentrated in slot গ (ga) (10.0% mean flip rate) and are almost absent in ক (ka) (0.1%). Most of them (110 of 183 for BanglaBERT with slot) turn a C2 prediction back into the template level C3: the matching scenario is what lets the model keep a template-breaking C2 label. In the human labels, the same question paired with a different stimulus of the same subject keeps its level in 97.8% of cases, and the size of the stimulus difference does not matter. The few stimulus properties with a measurable association — person-centred and quoted-speech scenarios slightly lower the odds of C3 in গ; longer and data-bearing stimuli slightly raise the odds of C2 in খ — have odds ratios within 0.86–1.43 per SD, an order of magnitude weaker than subject effects, and only one of them (quoted speech in গ) survives Holm correction for multiple testing. In short, a change in the stimulus changes the level only at the margin and only in the variable slots (খ, গ); level changes across creative questions are driven by the question wording and by subject conventions.
<!-- AUTO-RESULTS:END -->
