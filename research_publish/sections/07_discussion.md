## 6. Discussion

### 6.1 The level is set by the question, not by the stimulus

Seven analyses that make different assumptions agree. Held-out mutual information, V-usable information,
transformer ablations, matched human labels, a regression on stimulus properties, counterfactual edits and
the behaviour of a model built to use the stimulus all show that **the cognitive level of a Srijonshil
sub-question is determined by the question: its slot in the template and the cognitive cue in its
wording**. Once slot and question are known, the stimulus adds 0.38 % of the label entropy (logistic
regression) or an amount indistinguishable from zero (BanglaBERT, calibrated). The human labels say the same:
the same question under a different stimulus of the same subject keeps its level in 97.8 % of pairs, and how
different the two stimuli are does not matter. Under the magnitude scale used throughout (below 1 % of
H(Y) negligible), the answer to RQ4 is that the stimulus has a negligible effect on the level.

This is not because the stimulus is ignored by design. Every gold label was assigned with the stimulus in
view, the গ question is defined by its relation to the scenario, and our models were given every opportunity
to use it. The stimulus carries little *additional* information because the NCTB template already encodes the
level in the slot and question writers state the expected operation in the directive (*ব্যাখ্যা করো*,
*মূল্যায়ন করো*, *তুমি কি একমত?*). The stimulus is shared by all four sub-questions of a creative question, so
on its own it cannot separate their levels. What it does carry is relational (how much of the scenario a
question reuses), and that information duplicates the slot. The pattern resembles hypothesis-only and
question-only baselines in natural language inference and reading comprehension (Gururangan et al., 2018;
Poliak et al., 2018; Kaushik & Lipton, 2018), with one difference: there the context-free baseline exposes a
dataset artefact, whereas here the template is the intended design.

### 6.2 Where the stimulus does matter

The stimulus is not irrelevant everywhere. Its effect is confined to slot গ, to the C2-versus-C3 decision, and
to the subjects where that decision varies (Bangladesh & Global Studies and Business Studies). Three results
locate it. First, the pointwise information gain of the stimulus is clearly positive only for গ items of these two
subjects (0.064 and 0.047 bits per item; below 0.004 bits in every other subject × slot cell). Second, when the stimulus of a trained BanglaBERT is removed or replaced, 5–8 % of গ predictions
change, against at most 1.6 % in খ and none in ক and ঘ, and most changes move a C2 prediction back to the
template level C3. Third, on the template-breaking items a model trained with a mismatched stimulus makes 21
more errors than the model with the true stimulus (p = 0.0003). The scenario is therefore read precisely when
an item departs from the template. Yet the matching scenario is not reliably better than no scenario (18 vs 11
items, p = 0.26), and in the human labels a cross-subject pair disagrees seventeen times more often than a
same-subject one (37.5 % vs 2.2 %). The departures are better explained by **subject-specific labelling conventions** than by
scenario content. The clearest case is the directive *ব্যাখ্যা করো* in গ, which Bangladesh & Global Studies
labels as C2 (understanding) in 41–46 % of items and five other subjects almost never do, whether or not the
question cites the scenario.

For the stimulus properties we tested, the answer to RQ5 is narrow. In গ, scenarios built around named
persons or quoted speech slightly lower the odds of the template level (OR 0.86 per SD); in খ, longer and
data-bearing stimuli slightly raise the odds of C2. Only the quoted-speech effect survives correction for
multiple testing, and all are one to two orders of magnitude weaker than the subject effects. Changing the
stimulus changes the level only at the margin, only in the variable slots, and mostly by restoring the
template.

### 6.3 Implications for models

**The slot is a strong prior, and template-breaking accuracy is the measure that separates models.** With all
inputs every trained model lies within 0.6 macro-F1 points of the others and about one point above a
four-entry lookup table. Benchmarks on creative questions should therefore report accuracy on
template-breaking items and the question-only setting, where differences between models are real. The BanglaBERT models lead both (0.939 macro-F1 from the
question; 57–61 % of template-breaking items). BanglaBERT, an ELECTRA-style encoder (Clark et al., 2020)
pre-trained on a large Bangla corpus, is significantly better than the older BERT-based bangla-bert-base,
but statistically tied with the multilingual MuRIL and XLM-R from the question alone. Classical TF-IDF models remain strong when the slot is known (0.970), at a
small fraction of the training cost, but recover only a quarter to a third of the template-breaking items.
Boosting Bloom-verb features (Gani et al., 2024) adds nothing once question-type cues are explicit.

**A model built to use the stimulus learned not to.** SAGT gives the stimulus its own encoder,
question-to-stimulus attention and an inspectable gate. Its gate converged to a slot switch: open for every
ঘ item, shut for everything else, whatever the true level or the scenario. Its predictions are invariant to
every stimulus edit we applied, including deletion. This negative result is informative rather than a
failure of optimisation: with a gate free to admit the stimulus wherever it reduces the loss, the training
signal did not reward admitting it. An architecture that reads the stimulus more closely is unlikely to help
until labels depend on the stimulus more than they do in current data.

**Absolute attribution is a poor guide to reliance on a long input.** Integrated Gradients assigns the
stimulus a large share of the absolute attribution simply because it has many more tokens than the question.
Per-token and signed measures, the gate and counterfactual edits give a consistent picture; absolute
attribution shares on their own would have overstated the stimulus.

### 6.4 Implications for assessment practice

For item writers and reviewers the results are reassuring: an item's intended cognitive level is legible from
the question itself, so an automated checker that reads the question and its slot can flag mismatches without
reading the scenario. Swapping or editing the scenario of an existing item is unlikely to change the level
it measures, as long as the question's directive stays the same. The subject differences point to a practical
step: the boards and annotators should agree on how গ items phrased as *ব্যাখ্যা করো* are to be classified,
since the same wording receives C2 in one subject and C3 in another. A level classifier cannot assess the
quality of a scenario; that remains a task for human review.

### 6.5 Limitations

* **Annotation.** Each item has one label assigned by the research team and reviewed for consistency; no
  independent second annotation was available, so inter-annotator agreement could not be measured. 63 items
  whose text recurs with conflicting labels set an upper bound of 99.88 % for any text-only classifier.
* **Few informative items.** Only 117 test items (3.8 %) break the template, 81 of them in one subject, so
  template-breaking accuracies have wide intervals and per-subject results for the three small subjects rest
  on 28–68 test items.
* **Single training runs.** Each transformer and each ablation setting was trained once (seed 42) to fit the
  GPU budget. Our intervals cover test-sample variation but not training-seed variation; contrasts of
  ±0.02 bits between single runs should not be over-read. The `--full` option of the released code adds
  seed replicates.
* **Truncation.** Cross-encoders see the first 256 tokens of the pair (320 for M7 and M9) and SAGT the first
  192 stimulus tokens, so the tail of long stimuli is unseen; the truncation experiment suggests the effect is
  small (≤ 1.1 % flips at 25 % length).
* **Counterfactual edits are out of distribution.** Empty, swapped and truncated stimuli never occur in
  training, so counterfactual flip rates measure model sensitivity, not how human annotators would relabel
  an edited item.
* **Scope.** The data cover seven subjects and classes 6–12 of the Bangladeshi curriculum and the C1–C4 scale;
  conclusions about the stimulus apply to this template-based format and need not transfer to free-form
  scenario-based assessment.

### 6.6 Ethical considerations

The data come from published textbooks, guidebooks and examination papers and contain no personal
information about students. Automatic level classification is intended to support, not replace, teachers
and item reviewers: a model that agrees with the template 96 % of the time can lend false confidence to a
mislabelled item, and the subject-specific conventions we document show that "correct" labels are partly a
matter of local practice. Predictions should be used to prioritise human review, not to grade students or
reject items automatically.
