# Does the Stimulus Matter? A Multi-Subject Benchmark and Stimulus-Aware Transformers for Bloom-Level Classification of Bangla Creative (Srijonshil) Questions

**Ilteza Rahman, Maeesha Ishrat, Arafatul Islam Asif**
Department of Computer Science & Engineering, Metropolitan University, Sylhet, Bangladesh

---

## Abstract

<!-- ABSTRACT -->

**Keywords:** Bloom's taxonomy · cognitive-level classification · Bangla NLP · educational NLP · Srijonshil
questions · BanglaBERT · V-usable information · counterfactual analysis

## 1. Introduction

Bloom's taxonomy (Bloom et al., 1956), and its revision (Anderson & Krathwohl, 2001; Krathwohl, 2002), is the
standard framework for describing the cognitive demand of an assessment item, from recalling a fact, to
explaining it, to applying it in a new situation, to analysing and evaluating. Since the late 2000s the national
curriculum of Bangladesh (NCTB) has built its secondary and higher-secondary examinations around a
Bloom-aligned item type, the **সৃজনশীল প্রশ্ন (Srijonshil, “creative” question)**. Every creative question
opens with an **উদ্দীপক (Uddipok, stimulus)** — a short scenario, passage, poem, table or case study — and
continues with four sub-questions that are meant to climb the taxonomy: **ক** tests knowledge (C1), **খ**
comprehension (C2), **গ** application of a concept to the stimulus (C3) and **ঘ** higher-order skills such as
analysis and evaluation (C4). Large numbers of these items are written every year by teachers, examination boards
and commercial guidebooks, and whether an item actually measures the level it claims to is a recurring concern
of teachers and examiners. Automatic cognitive-level classification would let item writers check their
questions, let examiners audit papers, and let tutoring systems generate and select questions at a target
level.

Automatic Bloom classification has been studied for English and other languages with rule-based systems
(Haris & Omar, 2012; Jayakodi et al., 2015), classical machine learning (Yahya & Osman, 2011; Osman & Yahya,
2016; Gani et al., 2024), recurrent and convolutional networks (Cheng et al., 2021; Hossain et al., 2025) and
fine-tuned transformers (Zhang et al., 2021; Banujan et al., 2023). For Bangla the evidence is thin: the closest
work classifies isolated computer-science questions (Hossain et al., 2025), and the Bangla educational datasets
built from NCTB material target question answering rather than cognitive level (Eyasir et al., 2026; NCTB-QA;
SSC-BanglaTutor, 2026). No public resource or benchmark exists for Srijonshil sub-questions.

Creative questions also raise a scientific question that isolated exam questions do not. Each sub-question is
attached to a stimulus, and the গ item in particular is defined by its relation to that stimulus (“apply the
concept to the situation in the উদ্দীপক”). It is therefore natural to ask — as the literature review behind
this work does (Section 2.6.4) — **whether the cognitive level of a sub-question depends on its stimulus, and
by how much, or whether it is determined by the question itself** (its slot and its question type: *কী?, কেন?,
ব্যাখ্যা করো*, …). The answer matters for practice (should a classifier, or a human reviewer, read the
stimulus?) and for test design (does changing the scenario change what an item measures?). It cannot be
answered by comparing two classifiers' accuracies alone, because the slot template already predicts most
levels and because a model can use the stimulus for spurious reasons (e.g. to recognise the subject).

### Research questions

The original research proposal posed three questions; the analysis of the collected data led us to refine
the third and add two more:

* **RQ1 (dataset).** How can Srijonshil questions, with their উদ্দীপক, be structured, cleaned and annotated
  for Bloom-level classification, and what are the properties of the resulting labels?
* **RQ2 (models).** Which classical, recurrent and transformer models classify sub-questions into C1–C4 best,
  overall, per subject, and on subjects unseen during training?
* **RQ3 (stimulus as input).** How does including or excluding the উদ্দীপক change classification performance?
* **RQ4 (stimulus vs. question form).** How much of the cognitive level is determined by the stimulus, and how
  much by the question form (slot and question type)?
* **RQ5 (stimulus-driven change).** How do changes in the stimulus drive changes in the cognitive level?

### Contributions

1. **SrijonBloom**, a multi-subject dataset of 5,129 creative questions and 20,502 sub-questions from seven
   subjects and classes 6–12, labelled C1–C4, with a fully documented and reproducible cleaning pipeline
   (Unicode normalisation that removes all BanglaBERT `[UNK]` tokens, label verification, near-duplicate
   grouping) and a leakage-safe split (Section 3).
2. **A benchmark of eleven models** spanning every family in the Bloom-classification literature — rules,
   TF-IDF SVM, verb-weighted logistic regression, BiLSTM-attention, AM-BiGRU-CNN, four fine-tuned Bangla and
   multilingual transformers and a BERT–BiLSTM hybrid — evaluated under identical protocols in five input
   settings, three scopes (pooled, per subject, leave-one-subject-out) and with cluster-bootstrap confidence
   intervals and paired significance tests (Sections 4–5).
3. **SAGT**, a Stimulus-Aware Gated Transformer that encodes the question and the stimulus separately, reads
   the stimulus through question-to-stimulus cross-attention, admits it through an inspectable scalar gate,
   and is trained with an ordinal loss (Section 4.3).
4. **A triangulated analysis of stimulus dependence** combining held-out mutual information, V-usable
   information with Shapley attribution (Xu et al., 2020; Ethayarajh et al., 2022), seed-replicated
   transformer ablations with a placebo stimulus, a natural experiment on matched questions, cluster-robust
   regression on stimulus properties, counterfactual stimulus interventions and Integrated Gradients
   (Sections 4.4 and 5.4).
5. **Practical findings**: the slot template alone explains 90 % of the label entropy; the stimulus adds
   little measurable information once the question is known; and the residual departures from the template
   are explained by subject-specific annotation conventions rather than by stimulus content.

## 2. Related Work

### 2.1 Bloom's taxonomy and the Srijonshil format

Bloom et al. (1956) ordered cognitive objectives into six levels (Knowledge, Comprehension, Application,
Analysis, Synthesis, Evaluation). The revised taxonomy (Anderson & Krathwohl, 2001; Krathwohl, 2002) renamed
them Remember, Understand, Apply, Analyze, Evaluate and Create and separated a knowledge dimension from the
cognitive-process dimension. NCTB's creative-question format collapses the upper levels into four: C1
knowledge (জ্ঞান), C2 comprehension (অনুধাবন), C3 application (প্রয়োগ) and C4 higher-order skills
(উচ্চতর দক্ষতা). Unlike the isolated items studied in most Bloom-classification work, a Srijonshil
sub-question shares a stimulus with three siblings, and its intended level is fixed by its position.

### 2.2 Automatic Bloom-level classification

**Rules and classical machine learning.** Early systems mapped Bloom action verbs and POS patterns to levels
(Haris & Omar, 2012; Jayakodi et al., 2015). Yahya & Osman (2011) trained a linear-kernel SVM on 272 English
e-learning questions (87.4 % accuracy but only 39.3 % macro-F1), and Osman & Yahya (2016) added syntactic
features. Gani et al. (2024) compared machine-learning, deep-learning and generative models on 1,693
assessment items: logistic regression over ETFPOS-IDF, a TF-IDF variant that up-weights verbs, was best
(87.1 %), ahead of fine-tuned RoBERTa-base (82.9 %) and zero-shot GPT-3.5 (61.8 %). Data augmentation with
synonym replacement has been used to train SVMs on very small sets (600 sentences, 94 %).

**Neural models.** Cheng et al. (2021) proposed AM-BiGRU-CNN — word-level attention, a BiGRU and a multi-kernel
CNN over skip-gram embeddings — for 9,167 Chinese MOOC posts, reaching 84.21 % accuracy and outperforming a
fine-tuned BERT (76.41 %). Zhang et al. (2021) fine-tuned BERT-base on 504 computing-education questions
(Canterbury QuestionBank); class imbalance limited six-class accuracy to 59.2 % (≈ 83 % with three merged
classes). Banujan et al. (2023) combined BERT with an LSTM on 15,000 undergraduate examination items (88.7 %,
significantly ahead of LSTM-GloVe and ANN-TF-IDF). For Bangla, Hossain et al. (2025) classified 20,888
computer-science questions; a concatenated LSTM with attention was best (82.0 %), ahead of an encoder–decoder
(78.0 %), XGBoost (68.0 %) and KNN (53.0 %).

Two observations from this literature shape our design. First, results are not comparable across studies
(different languages, label sets, sizes and protocols), so we re-implement representative models of every
family on one dataset and one protocol. Second, accuracy hides minority-class failure (Yahya & Osman's 87 %
accuracy with 39 % macro-F1), so we report macro-F1, per-class F1, quadratic-weighted κ for the ordinal
levels, calibration, and accuracy on the items that depart from the template.

### 2.3 Bangla language models

Bangla NLP has moved from rule-based morphology to pre-trained transformers. **BanglaBERT** (Bhattacharjee et
al., 2022), an ELECTRA discriminator (Clark et al., 2020) pre-trained on 27.5 GB of Bangla text, scores 77.09 on
the BLUB benchmark and matches XLM-R-large (Conneau et al., 2020) at about a quarter of the compute.
**bangla-bert-base** (Sarker, 2020), a BERT model trained on OSCAR and Wikipedia, reached 84.05 % on Bangla
technical-domain classification, ahead of mBERT and Bengali ELECTRA (Ghosh & Senapati, 2021). **MuRIL**
(Khanuja et al., 2021) is a BERT model trained on 17 Indian languages with transliterated and translated data.
Hybrid designs that put extra modules on top of BanglaBERT — a GAN discriminator for intent classification
(GAN-BnBERT, 96.73 %; Hasan et al., 2023) or a sentiment lexicon — report gains over the plain encoder.

### 2.4 Bangla educational datasets

Recent Bangla educational resources are built from native curriculum material rather than translation:
NCTB-QA (87,805 question–answer pairs from 50 NCTB textbooks; Eyasir et al., 2026), SSC-BanglaTutor (11,286
hint-based science QA entries; BanglaBERT 97.87 %), and the open-domain BanglaQuAD (30,808 pairs). None of them
annotates cognitive level, and none models the stimulus–sub-question structure of creative questions.

### 2.5 Measuring what an input contributes

Asking whether the stimulus “matters” is an instance of a general question in NLP: how much does each part of
the input contribute to the label? Partial-input baselines revealed that many reading-comprehension questions
can be answered without the passage (Kaushik & Lipton, 2018) and that NLI labels can be predicted from the
hypothesis alone (Gururangan et al., 2018; Poliak et al., 2018). **V-usable information** (Xu et al., 2020)
formalises the information a model family can extract from an input as a drop in held-out cross-entropy, and
**pointwise V-information** (Ethayarajh et al., 2022) measures it per example; Shapley values (Shapley, 1953)
distribute it fairly among correlated feature groups. **Counterfactual** edits of the input (Kaushik et al.,
2020) and **Integrated Gradients** (Sundararajan et al., 2017) show how predictions respond to, and where they
draw on, each part of the input. We combine these tools — together with a natural experiment and
cluster-robust regression (Cameron & Miller, 2015) — to study the stimulus, which to our knowledge has not been
done for Bloom-level classification.

## 3. The SrijonBloom Dataset

### 3.1 Collection and annotation

Creative questions were collected from NCTB textbooks, guidebooks, school and college test papers and SSC/HSC
board examination papers for classes 6, 7, 8, 9, SSC and HSC. Printed material was digitised with OCR-assisted
extraction and verified manually. Each record stores metadata (class, subject, chapter or story, topic,
source, year), the stimulus, the four sub-questions ক–ঘ and one cognitive-level label per sub-question
(C1–C4), assigned by the research team following the revised Bloom's taxonomy and the NCTB guidelines and then
reviewed for consistency. The workbook has one tab per subject; Business Studies groups Entrepreneurship,
Business Organisation & Management and Finance & Banking, and Home Science is combined with Work & Life
Education. Islamic Studies was added to the subjects listed in the proposal.

### 3.2 Cleaning and normalisation

A reproducible pipeline (released with the data) converts the workbook into analysis-ready files:

1. **Structural repair.** Bilingual two-row headers are detected and mapped to canonical columns; 470 empty
   duplicated columns are dropped; one row with shifted cells is re-aligned.
2. **Cleaning.** Slot markers (`ক.`, `(খ)`), score marks and markup are stripped from questions, since a
   leftover marker would leak the label.
3. **Unicode normalisation.** NFC, unification of precomposed and decomposed nukta letters (য়, ড়, ঢ় are
   Unicode composition exclusions), removal of zero-width characters, and unification of quotes, dashes and
   digits — 20,569 edits in total. Before normalisation **50.8 % of questions and 77.7 % of stimuli contained
   BanglaBERT `[UNK]` tokens; afterwards 0.0 %.**
4. **Label verification.** Label cells mixed codes and names (“C3”, “C3 – প্রয়োগ”, “C4 (Analyze)”). The
   code is treated as authoritative; 292 cells carried a consistent name, 115 a name that contradicted the
   code (logged), and 5 were missing.
5. **De-duplication.** 16 exact duplicate creative questions were removed; 6 sub-questions without text or a
   valid label were dropped. Stimuli reused with small edits were grouped by character-n-gram TF-IDF
   similarity (cosine ≥ 0.85): 164 groups covering 345 creative questions.
6. **Label consistency.** 1,513 question texts occur more than once; 25 of them (63 items) carry conflicting
   labels, which caps the accuracy of any text-only classifier at 99.88 %.

### 3.3 Statistics

The final dataset contains **5,129 creative questions and 20,502 labelled sub-questions** (Table 1). Labels are
nearly balanced: C1 25.8 %, C2 27.5 %, C3 21.8 %, C4 24.9 %. The median sub-question has 9 words and the
median stimulus 49 words.

**Table 1.** SrijonBloom by subject. *Non-canonical* = sub-questions whose level differs from the template
level of their slot.

| subject | creative questions | sub-questions | classes | non-canonical |
|---|---:|---:|---|---:|
| Bangladesh & Global Studies (BGS) | 1,022 | 4,087 | 6–9, SSC | 13.3 % |
| Bangla 1st Paper (BAN) | 2,163 | 8,643 | 6–9, SSC, HSC | 0.2 % |
| Business Studies (BUS) | 1,331 | 5,323 | SSC, HSC | 4.8 % |
| Civics & Good Governance (CIV) | 366 | 1,462 | HSC | 0.8 % |
| Home Science & Work-Life (HOM) | 69 | 276 | 7 | 0.0 % |
| Agriculture Studies (AGR) | 46 | 184 | 7 | 0.0 % |
| Islamic Studies (ISL) | 132 | 527 | HSC | 0.0 % |
| **Total** | **5,129** | **20,502** | 6 – HSC | **4.0 %** |

### 3.4 The slot template and non-canonical items

Figure 1 shows the joint distribution of slot and level. ক is always C1, ঘ is C4 in 99.8 % of cases, and the
only real variation is in খ (152 items labelled C1 instead of C2) and গ (656 items labelled C2 instead of C3).
Predicting the template level of each slot is correct for **95.98 %** of all sub-questions (96.21 % of the test
split). This *structural prior* is the baseline every model must beat, and the **4.0 % non-canonical items**
are the only ones on which the text has to override the template. They are concentrated in two subjects: in
Bangladesh & Global Studies 42.3 % of গ items and 10.8 % of খ items are non-canonical, and in Business Studies
16.2 % of গ items; in Bangla, Home Science, Agriculture and Islamic Studies there are almost none.

![Figure 1](figures/slot_label_structure.png)

**Figure 1.** Level distribution within each slot (all subjects).

![Figure 2](figures/label_distribution_by_subject.png)

**Figure 2.** Level distribution by subject.

### 3.5 Splits

Splits are made at the level of creative questions, with all members of a near-duplicate stimulus group kept on
the same side, using stratified group k-fold (20 folds; 14 train / 3 validation / 3 test) stratified by
subject × presence of a non-canonical item (seed 42). This yields 14,320 / 3,094 / 3,088 sub-questions
(3,583 / 774 / 772 creative questions) with matching label and non-canonical distributions (test: 3.8 %
non-canonical). Unit tests verify that no stimulus group or creative question crosses a split boundary.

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
3. **Transformer ablation with a placebo.** BanglaBERT is fine-tuned on `q`, `q_slot`, `sq`, `sq_slot`
   (3 seeds each), `s_slot`, and on the placebo settings in which every item receives the stimulus of a
   different creative question of the same subject (derangement within subject). The placebo preserves input
   length, vocabulary and subject cues but breaks the link to the question, so CE(placebo) − CE(true stimulus)
   isolates the information carried by the *matching* stimulus. Per-item pointwise V-information gains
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
7. **Attribution.** Integrated Gradients (Sundararajan et al., 2017; 32 steps, [PAD] baseline) on the
   BanglaBERT cross-encoders gives the share of attribution on the slot marker, the question and the
   stimulus; the SAGT gate and cross-attention give a model-internal view.

### 4.5 Evaluation protocol

All models use the same split and are evaluated in three **scopes**: *combined* (one model for all subjects),
*per subject* (the combined model evaluated on each subject's test items, and subject-specific models where
a subject has enough training data), and *leave-one-subject-out* (LOSO: train on six subjects, test on all
items of the seventh). **Metrics**: accuracy, macro-F1 (primary), weighted F1, macro precision and recall,
Matthews correlation, quadratic-weighted κ (QWK, for the ordinal levels), mean absolute level error, log-loss,
expected calibration error (15 bins), per-class F1, and **non-canonical accuracy**. **Uncertainty**: 95 %
confidence intervals from a cluster bootstrap over creative questions (1,000 resamples), since the four
sub-questions of a creative question are not independent; models are compared with exact McNemar tests on
paired predictions with Holm correction, and with paired cluster-bootstrap CIs of the macro-F1 difference.
Model selection uses only the validation split. Experiments ran on one NVIDIA RTX 3050 (4 GB).

## References

*Entries without a venue are cited as they appear in the project literature review (`research/Literature Review/`); complete their bibliographic details before submission.*

Anderson, L. W., & Krathwohl, D. R. (Eds.). (2001). *A Taxonomy for Learning, Teaching, and Assessing: A Revision of Bloom's Taxonomy of Educational Objectives*. Longman.

Banujan, et al. (2023). Revolutionising educational assessment: Automated question classification using Bloom's taxonomy and deep learning techniques – a case study on undergraduate examination questions.

Bhattacharjee, A., Hasan, T., Ahmad, W. U., Samin, K., Islam, M. S., Iqbal, A., Rahman, M. S., & Shahriyar, R. (2022). BanglaBERT: Language model pretraining and benchmarks for low-resource language understanding evaluation in Bangla. In *Findings of NAACL 2022*.

Bloom, B. S., Engelhart, M. D., Furst, E. J., Hill, W. H., & Krathwohl, D. R. (1956). *Taxonomy of Educational Objectives: The Classification of Educational Goals. Handbook I: Cognitive Domain*. David McKay.

Cameron, A. C., & Miller, D. L. (2015). A practitioner's guide to cluster-robust inference. *Journal of Human Resources, 50*(2), 317–372.

Cheng, et al. (2021). A cognitive level evaluation method based on a deep neural network for online learning: From a Bloom's taxonomy of cognition objectives perspective.

Clark, K., Luong, M.-T., Le, Q. V., & Manning, C. D. (2020). ELECTRA: Pre-training text encoders as discriminators rather than generators. In *ICLR 2020*.

Conneau, A., Kiela, D., Schwenk, H., Barrault, L., & Bordes, A. (2017). Supervised learning of universal sentence representations from natural language inference data. In *EMNLP 2017*.

Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzmán, F., Grave, E., Ott, M., Zettlemoyer, L., & Stoyanov, V. (2020). Unsupervised cross-lingual representation learning at scale. In *ACL 2020*.

Ethayarajh, K., Choi, Y., & Swayamdipta, S. (2022). Understanding dataset difficulty with V-usable information. In *ICML 2022*.

Eyasir, et al. (2026). NCTB-QA: A large-scale Bangla educational question answering dataset and benchmarking performance.

Gani, et al. (2024). Towards enhanced assessment question classification: A study using machine learning, deep learning, and generative AI.

Gebru, T., Morgenstern, J., Vecchione, B., Vaughan, J. W., Wallach, H., Daumé III, H., & Crawford, K. (2021). Datasheets for datasets. *Communications of the ACM, 64*(12), 86–92.

Ghosh, K., & Senapati, A. (2021). Technical domain classification of Bangla text using BERT.

Gururangan, S., Swayamdipta, S., Levy, O., Schwartz, R., Bowman, S. R., & Smith, N. A. (2018). Annotation artifacts in natural language inference data. In *NAACL 2018*.

Haris, S. S., & Omar, N. (2012). A rule-based approach in Bloom's taxonomy question classification through natural language processing. In *7th International Conference on Computing and Convergence Technology (ICCCT)*.

Hasan, et al. (2023). Bengali intent classification with generative adversarial BERT.

Hossain, et al. (2025). A deep learning approach for multiclass domain-specific question classification in computer science for Bangla language.

Hou, L., Yu, C.-P., & Samaras, D. (2016). Squared Earth Mover's distance-based loss for training deep neural networks. *arXiv:1611.05916*.

Jayakodi, K., Bandara, M., & Perera, I. (2015). An automatic classifier for exam questions in engineering: A process for Bloom's taxonomy. In *IEEE TALE 2015*.

Kaushik, D., & Lipton, Z. C. (2018). How much reading does reading comprehension require? A critical investigation of popular benchmarks. In *EMNLP 2018*.

Kaushik, D., Hovy, E., & Lipton, Z. C. (2020). Learning the difference that makes a difference with counterfactually-augmented data. In *ICLR 2020*.

Khanuja, S., et al. (2021). MuRIL: Multilingual representations for Indian languages. *arXiv:2103.10730*.

Krathwohl, D. R. (2002). A revision of Bloom's taxonomy: An overview. *Theory Into Practice, 41*(4), 212–218.

Osman, A., & Yahya, A. A. (2016). Classifications of exam questions using natural language syntactic features: A case study based on Bloom's taxonomy.

Poliak, A., Naradowsky, J., Haldar, A., Rudinger, R., & Van Durme, B. (2018). Hypothesis only baselines in natural language inference. In *\*SEM 2018*.

Sarker, S. (2020). BanglaBERT: Bengali mask language model for Bengali language understanding. GitHub: sagorbrur/bangla-bert.

Shapley, L. S. (1953). A value for n-person games. In *Contributions to the Theory of Games II*, 307–317.

Sundararajan, M., Taly, A., & Yan, Q. (2017). Axiomatic attribution for deep networks. In *ICML 2017*.

Xu, Y., Zhao, S., Song, J., Stewart, R., & Ermon, S. (2020). A theory of usable information under computational constraints. In *ICLR 2020*.

Yahya, A. A., & Osman, A. (2011). Automatic classification of questions into Bloom's cognitive levels using support vector machines. In *International Arab Conference on Information Technology*.

Zhang, J., Wong, C., Giacaman, N., & Luxton-Reilly, A. (2021). Automated classification of computing education questions using Bloom's taxonomy. In *Australasian Computing Education Conference (ACE '21)*.

*Additional Bangla educational resources discussed:* SSC-BanglaTutor: a curriculum-aligned Bengali dataset for intelligent tutoring systems (2026); BanglaQuAD: a Bengali open-domain question answering dataset (2024).
