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
| 3 | `transformer_ablation.py` | seed-replicated BanglaBERT fine-tuning on `q / q_slot / sq / sq_slot / s_slot` plus a **placebo** (`shufs_*`: stimulus of another creative question of the same subject) | does a SOTA encoder gain from the stimulus, and from the *matching* stimulus specifically? |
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
(and SAGT's for its counterfactuals); the ablation reuses m06's cached runs and only trains the extra seeds
and control settings.

<!-- AUTO-RESULTS:START -->
<!-- AUTO-RESULTS:END -->
