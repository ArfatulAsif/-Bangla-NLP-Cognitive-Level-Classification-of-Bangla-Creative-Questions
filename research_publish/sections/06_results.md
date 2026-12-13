## 5. Results

All results are on the held-out test split (3,088 sub-questions from 772 creative questions). Intervals are
95 % cluster-bootstrap CIs over creative questions; "template-breaking" refers to the 117 test items whose
level differs from the slot template (3.8 %).

### 5.1 Classification performance (RQ2)

**Table 3.** Test results in the two main settings. Macro-F1 with 95 % CI; TB = accuracy on the 117
template-breaking items.

| model | `q` macro-F1 | `q` TB | `sq_slot` macro-F1 | `sq_slot` TB | `sq_slot` QWK |
|---|---|---|---|---|---|
| slot rule (ক→C1 … ঘ→C4) | — | — | 0.962 [0.955, 0.969] | 0.0 % | 0.983 |
| M1 rule-based question type | 0.860 [0.848, 0.873] | 34.2 % | — | — | — |
| M2 TF-IDF + linear SVM | 0.920 [0.910, 0.930] | 42.7 % | 0.968 [0.961, 0.975] | 23.1 % | 0.986 |
| M3 Bloom-verb-weighted LR | 0.922 [0.912, 0.932] | 45.3 % | 0.970 [0.963, 0.976] | 32.5 % | 0.987 |
| M4 concatenated BiLSTM-attention | 0.927 [0.917, 0.936] | 28.2 % | 0.969 [0.962, 0.975] | 36.8 % | 0.986 |
| M5 AM-BiGRU-CNN | 0.927 [0.918, 0.937] | 45.3 % | 0.969 [0.962, 0.975] | 37.6 % | 0.986 |
| M6 BanglaBERT | **0.939** [0.930, 0.948] | 52.1 % | 0.972 [0.967, 0.978] | **57.3 %** | 0.988 |
| M7 bangla-bert-base | 0.923 [0.913, 0.933] | 36.8 % | 0.967 [0.960, 0.974] | 39.3 % | 0.985 |
| M8 MuRIL | 0.935 [0.925, 0.943] | 32.5 % | 0.971 [0.965, 0.977] | 53.0 % | 0.987 |
| M9 XLM-R | 0.936 [0.927, 0.945] | 36.8 % | 0.970 [0.963, 0.976] | 28.2 % | 0.986 |
| M10 BanglaBERT + BiLSTM | 0.939 [0.930, 0.948] | **60.7 %** | **0.973** [0.967, 0.979] | 47.0 % | 0.988 |
| M11 SAGT (ours) | 0.938 [0.928, 0.946]† | 49.6 %† | 0.971 [0.964, 0.977] | 47.0 % | 0.987 |

† SAGT needs a stimulus, so its question-side figure is the `sq` setting.

**Reading the question alone** (`q`, the classical Bloom task) separates the models. BanglaBERT reaches 0.939
macro-F1 and is significantly better than the recurrent models (Δ = +0.012 to +0.013, Holm-adjusted McNemar
p ≤ 0.024), the classical models (Δ = +0.018 to +0.020, p ≤ 0.001), bangla-bert-base (Δ = +0.016, p < 0.001)
and the rule-based classifier (Δ = +0.079); it is statistically tied with the BanglaBERT hybrid, XLM-R and
MuRIL (p ≥ 0.57). The Bloom-verb boost of M3 adds little once cue features are present: the selected boost
was β = 1 (no boost) in three of four settings.

**With all inputs** (`sq_slot`) the models converge. The ten trained models span 0.967–0.973 macro-F1 and none
differs significantly from the best (BanglaBERT hybrid, 0.973; all Holm-adjusted p ≥ 0.24). The reason is the
slot: the rule ক→C1, খ→C2, গ→C3, ঘ→C4 alone scores 0.962. The best models beat it significantly but by about
one point (hybrid +0.011 [+0.006, +0.017], McNemar p = 6·10⁻⁵; BanglaBERT +0.010 [+0.004, +0.016],
p = 0.002), because they repair template-breaking items (BanglaBERT is right on 67 items the rule gets wrong)
at the cost of a few template-following ones (35). Template-breaking accuracy is therefore the informative
number (Figure 3): classical and recurrent models recover 23–38 % of these items, BanglaBERT 57 %. The
proposed SAGT is on par with the other transformers in macro-F1 (0.971; p = 0.97 against the best) but does
not improve template-breaking accuracy (47 %); Section 5.4 shows why.

![Figure 3](figures/noncanonical_tradeoff.png)

**Figure 3.** Overall accuracy against accuracy on template-breaking items for every model and input
setting. The dashed line is the slot-only rule.

### 5.2 Subjects (per-subject and cross-subject results)

**Per subject** (combined model evaluated on each subject's test items, `sq_slot`), Bangla 1st and 2nd paper
(0.997–0.998), Civics (0.982–0.996) and the three small subjects (Home Science, Agriculture, Islamic Studies:
0.96–1.00 on only 40, 28 and 68 test items) are nearly solved. Business Studies is harder (0.961–0.979) and
Bangladesh & Global Studies hardest for every model (0.885–0.903). The ranking follows the template-breaking
items: 81 of the 117 are in Bangladesh & Global Studies and 32 in Business Studies. With the question alone,
Bangladesh & Global Studies is again lowest (0.80–0.87) and the small subjects vary most (Home Science 0.69–0.93).

![Figure 4](figures/per_subject_heatmap_sq_slot.png)

**Figure 4.** Per-subject macro-F1 of every model in the `sq_slot` setting.

**Subject-specific models** gain little over the combined model: in `sq_slot` the difference is within
±0.01 for most subjects, with a consistent small gain only for Bangladesh & Global Studies (+0.003 to +0.027),
where a subject-specific model can learn that subject's convention for গ. With the question alone and little
data, pooling subjects helps the neural models (e.g. Islamic Studies: AM-BiGRU-CNN −0.28 when trained alone).

**Leave-one-subject-out** (Figure 5) measures whether the question-form → level mapping transfers to a subject
the model has never seen. From the question alone, BanglaBERT averages 0.862 macro-F1 over the seven held-out
subjects (0.799–0.913), against 0.939 in-distribution; the classical models average 0.819, barely above the
rule-based classifier (0.805). With the slot available, logistic regression reaches 0.86–1.00,
but for Bangladesh & Global Studies nothing beats the slot rule (0.862 vs 0.8625): an unseen subject's
departures from the template cannot be predicted from other subjects' data.

![Figure 5](figures/loso_heatmap_q.png)

**Figure 5.** Leave-one-subject-out macro-F1 from the question alone.

### 5.3 The stimulus as an input (RQ3)

Across every model that was trained with and without the stimulus, adding it changes macro-F1 by
−0.009 to +0.008 from the question alone and by 0.000 to +0.002 when the slot is also given (Figure 6). For
BanglaBERT neither change is significant (`q` → `sq`: 0.939 → 0.945, McNemar p = 0.11; `q_slot` → `sq_slot`:
0.971 → 0.972, p = 0.60), whereas adding the slot to the question is (0.939 → 0.971, p = 10⁻¹⁷).

![Figure 6](figures/setting_gain.png)

**Figure 6.** Macro-F1 of each model under each input setting.

In information terms (Figure 7; temperature-scaled cross-entropy), BanglaBERT gains 0.140 bits from the slot
given the question and 0.056 bits from the question given the slot, but only +0.007 bits [−0.012, +0.028] from
the stimulus given the question and −0.003 bits [−0.020, +0.014] given question and slot: both are
indistinguishable from zero. Replacing each stimulus with a random stimulus of the same subject (placebo)
leaves macro-F1 unchanged (0.971 vs 0.972, p = 0.71), and the placebo model is even slightly better
calibrated (the true stimulus is −0.020 bits [−0.039, −0.003] relative to it): trained on uninformative
stimuli, it learns to ignore them and relies on slot and question, which is the better bet for the 96 % of
items that follow the template.

The template-breaking items are the exception. There the true-stimulus model is right on 27 items that the
placebo model gets wrong and wrong on 6 that it gets right (p = 0.0003). Against no stimulus at all the split
is 18 vs 11 (p = 0.26). The model does read the scenario on exactly the items that depart from the template,
and a mismatched scenario misleads it there; but the matching scenario is not reliably better than none.

![Figure 7](figures/ablation_information_contrasts.png)

**Figure 7.** Conditional V-information gain of each input given the others (BanglaBERT, temperature-scaled,
95 % cluster-bootstrap CIs).

### 5.4 What determines the level: the question or the stimulus? (RQ4)

**Question form.** Table 4 gives the held-out mutual information between single factors and the level
(H(Y) = 1.996 bits). The slot alone explains 90.4 % of the label entropy and the question type (the
interrogative or directive cue) 67.6 %. An explicit reference to the stimulus explains 23.3 %, and the
subject, class and source of the item each explain less than 0.5 %. Slot and question type together explain
91.3 %, barely more than the slot alone: because the template ties each slot to a level, the two carry
largely the same information.

**Table 4.** Held-out mutual information I(X;Y) as a share of H(Y), with 95 % cluster-bootstrap CIs.

| factor | all items | খ + গ items | গ items only |
|---|---|---|---|
| slot | 90.4 [89.0, 91.8] | 66.7 | — |
| question type (cue) | 67.6 [65.5, 69.6] | 36.5 | 4.9 |
| refers to stimulus | 23.3 | 38.9 | 3.0 |
| subject | 0.4 | 3.4 | 32.3 |
| slot + question type | 91.3 | 69.9 | 4.9 |
| slot + question type + subject | 92.5 | 78.0 | 33.1 |

The informative case is slot গ, where the template level C3 holds for 87.1 % of items and almost all the
remaining items are labelled C2. Inside গ, the question type explains only 4.9 % of the remaining entropy and an explicit
reference to the stimulus 3.0 %, whereas the subject explains 32.3 %. The directive ব্যাখ্যা করো ("explain")
shows the pattern most clearly. It is labelled C2 in খ and C3 in গ; within গ, Bangladesh & Global Studies
labels it C2 in 41–46 % of items and Business Studies in 15 %, while the other five subjects almost never do
(at most 6 % in any cell). Whether the question cites the stimulus makes no consistent difference (BGS: 40.5 %
C2 without a citation, 45.9 % with one).

![Figure 8](figures/qform_information_kha_ga.png)

**Figure 8.** Held-out information about the level carried by each factor in slots খ and গ (share of H(Y)).

**Usable information.** The V-information decomposition (Figure 9) lets the five feature groups compete for the
1.911 bits that logistic regression can extract (95.7 % of H(Y)). Exact Shapley values assign 36.6 % of H(Y)
to the slot, 28.4 % to the question wording, 23.9 % to the question form, 5.6 % to the stimulus and 1.3 % to
metadata; restricted to slots খ and গ the shares are 29.2, 25.7, 18.2, 7.5 and 5.9 %. The Shapley share
overstates what only the stimulus provides, because Shapley values split redundant information equally among
the groups that carry it. The conditional quantity is the answer to RQ4: **once the slot and the question are
known, the stimulus adds 0.0075 bits [0.0018, 0.0126], 0.38 % of H(Y)**, and 0.0055 bits [0.0016, 0.0091]
once all other groups are known. In খ + গ items the figure is 0.0139 bits [0.0013, 0.0243], about 1.3 % of
the entropy of those items. The stimulus on its own carries 0.385 bits, but almost all of it is relational:
question–stimulus overlap features, which mirror the slot (গ and ঘ questions reuse about 2.1 stimulus words,
ক and খ questions 0.3–0.5), carry 0.359 bits, and the stimulus's own properties (length, numbers, persons,
quotations, tables) carry about 0.001 bits. The small conditional gain is concentrated in গ items of
Bangladesh & Global Studies (mean pointwise gain 0.064 bits) and Business Studies (0.047 bits) and is near
zero elsewhere.

![Figure 9](figures/vinfo_shapley.png)

**Figure 9.** Shapley decomposition of the usable information among the five feature groups (share of H(Y), 95 % cluster-bootstrap CIs).

**Natural experiment.** Many sub-questions recur with near-identical wording under different stimuli. Among
1,502 such pairs (899 with identical text) the two items receive different labels in 3.5 % of cases (2.0 % for
identical text; 4.3 % in খ, 0.9 % in গ). Disagreement does not grow with stimulus dissimilarity (logistic
coefficient 0.91, p = 0.47), but it does across subject boundaries: 2.2 % of same-subject pairs disagree
against 37.5 % (21 of 56) of cross-subject pairs (coefficient on same subject −3.24, p = 1.6·10⁻²²). Holding the
question fixed, a different stimulus within the same subject almost never changes the human label (Figure 10).

![Figure 10](figures/matched_pairs_disagreement.png)

**Figure 10.** Label disagreement between matched questions, by stimulus similarity and by subject.

**The model's own view.** SAGT can decide, item by item, how much stimulus evidence to admit, and it learned
a slot switch (Figure 11). The gate is open for every ঘ item (mean g = 0.996) and shut for every ক, খ and গ
item (mean g below 0.004), whatever the true level: the three ঘ items labelled C2 keep an open gate. গ questions
cite the stimulus as often as ঘ questions (75.6 % vs 75.8 %) and reuse as many of its words (overlap 0.210 vs
0.188), yet their gate stays shut. The gate's correlation with question–stimulus overlap (r = 0.217) equals
that of the ঘ-slot indicator alone (r = 0.217), so it carries no item-level judgement about the stimulus.

![Figure 11](figures/m11_gate_distribution.png)

**Figure 11.** SAGT stimulus gate per test item (logit scale), coloured by true level; right: template-breaking items only.

### 5.5 How do changes in the stimulus change the level? (RQ5)

**Which stimulus properties go with a different level.** Within the two slots where the level varies, a
binomial GLM with subject fixed effects (reference: Bangla) and standard errors clustered by stimulus group
relates the probability of the template level to standardised stimulus properties (Figure 12). In গ
(4,879 items from the four subjects whose গ labels vary), scenarios built around named persons (OR 0.86
[0.78, 0.95] per SD) or quoted speech (OR 0.86 [0.79, 0.94]) slightly lower the odds of C3, that is, raise the
odds of C2. In খ, longer stimuli (OR 1.32 [1.07, 1.64]) and stimuli with tables or data (OR 1.43 [1.03, 1.98])
slightly raise the odds of the template level C2. Numeric density, multi-part structure, lexical diversity,
question–stimulus overlap and an explicit reference to the stimulus have no detectable effect in either slot.
After Holm correction across the 16 stimulus tests only the quoted-speech effect in গ remains significant.
All these effects are small next to the subject effects: in গ the odds of C3 are 0.006 times as high in
Bangladesh & Global Studies as in Bangla, 0.024 times in Business Studies and 0.20 times in Civics.

![Figure 12](figures/stimulus_property_forest.png)

**Figure 12.** Odds ratios (per SD) of the template level for stimulus properties, with cluster-robust 95 % CIs.

**What happens when the stimulus is edited.** Holding each test question fixed, we removed its stimulus,
swapped in another, truncated it, or deleted the words it shares with the question, and re-scored the trained
models (Table 5, Figure 13).

**Table 5.** Share of test predictions that change under each stimulus edit (95 % cluster-bootstrap CI).

| edit | BanglaBERT `sq` | BanglaBERT `sq_slot` | SAGT `sq_slot` |
|---|---|---|---|
| remove the stimulus | 6.6 % [5.7, 7.4] | 1.7 % [1.3, 2.1] | 0.0 % |
| swap in a same-subject stimulus | 7.2 % [6.4, 8.1] | 1.9 % [1.5, 2.3] | 0.0 % |
| swap in another subject's stimulus | 7.7 % [6.8, 8.6] | 2.4 % [1.8, 2.9] | 0.0 % |
| keep the first 75 / 50 / 25 % | 0.9 / 1.6 / 2.4 % | 0.5 / 0.8 / 1.1 % | 0.0 % |
| delete words shared with the question | 4.2 % [3.5, 4.9] | 0.4 % [0.2, 0.6] | 0.0 % |

When the model knows the slot, no stimulus edit changes more than 2.4 % of its predictions, and the dose–
response to truncation is monotone but shallow. All changes happen in the variable slots: for BanglaBERT
`sq_slot`, 5.3–8.0 % of গ predictions and 1.3–1.6 % of খ predictions change under removal or swaps, and none
in ক or ঘ. Without the slot marker the model leans on the stimulus to locate the question (20–26 % of গ
predictions change), which shows what the stimulus is used for: recognising the type of sub-question, a role
the slot fills directly. The direction is informative. Removing the stimulus changes 51 predictions, 32 of
them from C2 to C3; swapping in another subject's stimulus changes 73, 45 of them from C2 to C3. Without its
own scenario the model falls back on the template, so the true stimulus is what supports a template-breaking
C2 prediction for some গ items. This matches the template-breaking analysis of Section 5.3. Deleting the
words a question shares with its scenario hardly matters once the slot is known (0.4 %) and even raises
accuracy slightly (0.9725 → 0.9741). SAGT does not change a single prediction under any edit, consistent with
its gate.

![Figure 13](figures/counterfactual_flip_by_slot.png)

**Figure 13.** Share of predictions changed by each stimulus edit, by slot (shared colour scale).

**Where the model looks.** Integrated Gradients on BanglaBERT `sq_slot` (397 test items: all 117
template-breaking items and a stratified sample of the rest; median completeness error 1.1 % of the logit
change) assigns 44 % of the absolute attribution to the stimulus, 36 % to the question and the rest to the slot
marker. This share reflects length, not reliance: the median stimulus has 64 tokens against 12 for the
question, and per token the question receives 3.9 times as much attribution (3.4–4.8 times in every slot,
Figure 14). In signed terms, the stimulus contributes a median of 10 % of the net evidence for the predicted
level (0.5 % in the model without the slot marker). Taken together with the counterfactual edits and the SAGT
gate, the attribution confirms that the question carries the evidence and the stimulus is consulted at the
margin.

![Figure 14](figures/ig_per_token.png)

**Figure 14.** Mean absolute Integrated-Gradients attribution per question token and per stimulus token, by
slot (BanglaBERT `sq_slot`); labels give the median question/stimulus ratio.
