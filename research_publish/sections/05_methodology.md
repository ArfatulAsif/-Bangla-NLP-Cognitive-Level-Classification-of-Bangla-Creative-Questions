## 4. Methodology

### 4.1 Task and input settings

Given a sub-question *q* in slot *k* ∈ {ক, খ, গ, ঘ} of a creative question with stimulus *s*, predict its level
*y* ∈ {C1, C2, C3, C4}. To measure what each input contributes (RQ3), every model is trained and evaluated on
one or more **views** of the item:

| setting | question | slot | stimulus |
|---|:-:|:-:|:-:|
| `slot` | | ✔ | |
| `q` | ✔ | | |
| `q_slot` | ✔ | ✔ | |
| `sq` | ✔ | | ✔ |
| `sq_slot` | ✔ | ✔ | ✔ |
| `s_slot` (ablation) | | ✔ | ✔ |
| `shufs_q`, `shufs_q_slot` (placebo) | ✔ | (✔) | stimulus of another creative question of the same subject |

`q` is the classical Bloom task (classify a question from its wording); `sq_slot` uses all the information an
examiner has.

### 4.2 Text processing

All models share the pipeline of Section 3.2. Classical and recurrent models additionally use a Bangla word
tokenizer, a **cue-preserving** stop-word list (interrogatives such as কী, কেন, কোন and directive verbs such
as ব্যাখ্যা, মূল্যায়ন are kept, because they carry the cognitive cue), and light suffix stripping. A curated
lexicon of 10 interrogative and 15 directive cue patterns, each with a gloss and the level that Bloom verb
tables assign to it, gives every question a *question type*, and a regular expression detects explicit
references to the stimulus (উদ্দীপক, উল্লিখিত, বর্ণিত …).

### 4.3 Models

We implement one or more representatives of every model family in the literature review (Table 2).

**Table 2.** Models. Lit. = closest prior work.

| # | model | input representation | lit. |
|---|---|---|---|
| M1 | rule-based question type | cue lexicon → level; slot template with cue overrides | Haris & Omar (2012) |
| M2 | linear SVM | word 1–2-gram + char 2–5-gram TF-IDF; stimulus TF-IDF + overlap; slot one-hot; sigmoid calibration | Yahya & Osman (2011) |
| M3 | Bloom-verb-weighted LR | M2 features with cue-term columns boosted by β ∈ {1,2,3} + cue one-hots | Gani et al. (2024) |
| M4 | concatenated BiLSTM-attention | skip-gram word2vec (200-d); separate BiLSTM + attention per input | Hossain et al. (2025) |
| M5 | AM-BiGRU-CNN | word attention → BiGRU → CNN (k = 2, 3, 4) | Cheng et al. (2021) |
| M6 | BanglaBERT | cross-encoder `[CLS] ক) q [SEP] s [SEP]` | Bhattacharjee et al. (2022) |
| M7 | bangla-bert-base | same | Sarker (2020) |
| M8 | MuRIL | same, frozen word embeddings | Khanuja et al. (2021) |
| M9 | XLM-R-base | same, frozen word embeddings | Conneau et al. (2020) |
| M10 | BanglaBERT + BiLSTM head | token states → BiLSTM → attention pool ⊕ [CLS] | Banujan et al. (2023) |
| M11 | **SAGT (ours)** | separate encoding, cross-attention, stimulus gate, ordinal loss | — |

Transformers (M6–M10) are fine-tuned with AdamW (learning rate 3·10⁻⁵, 2·10⁻⁵ for XLM-R; 5·10⁻⁴ for the M10
head), 10 % linear warm-up and linear decay, 4 epochs, mixed precision and early stopping on validation
macro-F1 (patience 2). Pairs are truncated on the stimulus side only (256 tokens; 320 for M7/M9). Recurrent
models train for up to 20 epochs (AdamW 10⁻³, patience 3). Classical models select their hyper-parameters on
the validation split. MuRIL and XLM-R freeze their 150–190 M-parameter word-embedding matrices so that training
fits in 4 GB of GPU memory.

#### Stimulus-Aware Gated Transformer (SAGT)

A cross-encoder (M6) can use the stimulus but cannot say how much it did, and the long stimulus competes
with the short question for the encoder's attention. SAGT instead encodes the two separately with a shared
BanglaBERT encoder:

  H_q = Enc(“ক) q”),  H_s = Enc(s)
  A = MultiHeadAttn(Q = H_q, K = V = H_s)                          (8 heads)
  q̄ = H_q[CLS],  c = LayerNorm(mean over question tokens of A)
  g = σ(MLP([q̄; c; q̄ ⊙ c; |q̄ − c|])) ∈ (0, 1)                     (stimulus gate)
  z = LayerNorm(q̄ + g·c) + e_slot,  ŷ = softmax(MLP(z))

The question tokens query the stimulus, as a student answering a গ question searches the scenario for the
relevant part; the matching features follow sentence-pair models (Conneau et al., 2017). The scalar gate *g*
decides how much stimulus evidence enters the representation and is read out per item as a model-internal
measure of stimulus reliance. Because the levels are ordered, the loss adds the squared Earth Mover's
Distance between the predicted and true cumulative distributions (Hou et al., 2016):
L = CE(ŷ, y) + 0.5 · Σₖ (F̂ₖ − Fₖ)², which penalises C1↔C4 confusions more than adjacent ones. New
layers use a learning rate of 10⁻⁴; question and stimulus are limited to 96 and 192 tokens.

### 4.4 Measuring the role of the stimulus (RQ3–RQ5)

We use seven complementary designs, each answering a different part of the question.

1. **Held-out mutual information per factor.** For a discrete factor X (slot, question type, interrogative,
   directive, explicit stimulus reference, subject, class, source, and combinations), I(X;Y) = H(Y) − H(Y|X),
   where p(y|x) is estimated on train+validation with add-½ smoothing and the conditional entropy is the
   cross-entropy on the test split. Held-out estimation prevents rare factor values from inflating the
   estimate. We report the share of H(Y) explained, overall, for খ+গ items and for গ items only.
2. **V-usable information with Shapley decomposition.** I_V(X→Y) = H(Y) − CE_V(Y|X) (Xu et al., 2020), the
   information a model family V can extract, measured as the reduction in held-out cross-entropy. With V =
   L2-regularised multinomial logistic regression (C tuned on validation log-loss), we fit all 2⁵ subsets of
   five feature groups — slot, question form (cue one-hots), question wording (TF-IDF), stimulus (TF-IDF,
   overlap and structural features) and metadata (subject, class, source) — and split I_V(all) among the
   groups with exact Shapley values. The conditional quantity I_V(S→Y | slot, question) =
   CE(slot, question) − CE(slot, question, stimulus) is the information the stimulus adds once the question is
   known.
3. **Transformer ablation with a placebo.** BanglaBERT is fine-tuned on `q`, `q_slot`, `sq`, `sq_slot` and on a
   placebo setting (`shufs_q_slot`) in which every item receives the stimulus of a different creative question
   of the same subject (derangement within subject); each setting is trained once (seed 42), and uncertainty
   comes from the cluster bootstrap over test items. The placebo preserves input
   length, vocabulary and subject cues but breaks the link to the question, so CE(placebo) − CE(true stimulus)
   isolates the information carried by the *matching* stimulus. Because single fine-tuning runs differ in
   calibration, every run's probabilities are temperature-scaled on the validation split (Guo et al., 2017)
   before cross-entropies are compared, and paired McNemar tests are also run on the template-breaking items. Per-item pointwise V-information gains
   log₂ p(y | sq_slot) − log₂ p(y | q_slot) (Ethayarajh et al., 2022) locate where the stimulus helps.
4. **Natural experiment.** Many sub-questions recur with nearly identical wording under different stimuli. We
   pair every খ/গ item with items of near-identical wording (character TF-IDF cosine ≥ 0.90) from a different
   stimulus group, and model label disagreement as a function of stimulus dissimilarity and of whether the two
   items come from the same subject (logistic regression).
5. **Stimulus properties.** Within খ and গ, a binomial GLM relates the probability of the template level to
   standardised stimulus properties (length, numeric density, tables/data, named persons, quoted speech,
   multi-part structure, lexical diversity), question–stimulus overlap, explicit stimulus reference, question
   length and subject fixed effects, with standard errors clustered by stimulus group (Cameron & Miller, 2015).
6. **Counterfactual stimulus interventions.** For trained stimulus-aware models (BanglaBERT `sq`, `sq_slot`
   and SAGT) we hold the question fixed and edit only the stimulus: remove it; replace it with a stimulus from
   the same or another subject; keep its first 75/50/25 % (dose-response); or delete the words it shares with
   the question (de-anchoring). We report flip rates with cluster-bootstrap CIs, the shift of the expected level
   E[level] = Σₖ k·p̂(Cₖ), Jensen–Shannon divergence and transition matrices, by slot.
7. **Attribution.** Integrated Gradients (Sundararajan et al., 2017) on the BanglaBERT cross-encoders, for the
   logit of the predicted class, from a [PAD] baseline with a 64-step trapezoidal path integral (median
   completeness error reported), gives the share of attribution on the slot marker, the question and the
   stimulus, the attribution per token, and the signed evidence of each segment; the SAGT gate and
   cross-attention give a model-internal view.

### 4.5 Evaluation protocol

All models use the same split and are evaluated in three **scopes**: *combined* (one model for all subjects;
every model), *per subject* (the combined model evaluated on each subject's test items for every model, plus
subject-specific models for M1–M6 and M11; classical models are trained for every subject, recurrent models
for subjects with at least 300 training items and transformers for subjects with at least 1,000), and
*leave-one-subject-out* (LOSO: train on six subjects, test on all items of the seventh; M1–M6, question-only
setting for M6). To fit the GPU budget, M7–M10 are trained on the `q` and `sq_slot` settings only. **Metrics**: accuracy, macro-F1 (primary), weighted F1, macro precision and recall,
Matthews correlation, quadratic-weighted κ (QWK, for the ordinal levels), mean absolute level error, log-loss,
expected calibration error (15 bins), per-class F1, and **non-canonical accuracy**. **Uncertainty**: 95 %
confidence intervals from a cluster bootstrap over creative questions (1,000 resamples), since the four
sub-questions of a creative question are not independent; models are compared with exact McNemar tests on
paired predictions with Holm correction, and with paired cluster-bootstrap CIs of the macro-F1 difference.
Model selection uses only the validation split. Experiments ran on one NVIDIA RTX 3050 (4 GB).
