# Does the Stimulus Matter? A Multi-Subject Benchmark and Stimulus-Aware Transformers for Bloom-Level Classification of Bangla Creative (Srijonshil) Questions

**Ilteza Rahman, Maeesha Ishrat, Arafatul Islam Asif**
Department of Computer Science & Engineering, Metropolitan University, Sylhet, Bangladesh

---

## Abstract

Bangladesh's secondary and higher-secondary examinations use creative (Srijonshil) questions: a stimulus
(উদ্দীপক) followed by four sub-questions ক–ঘ meant to test knowledge, comprehension, application and
higher-order ability (Bloom levels C1–C4). We present **SrijonBloom**, a dataset of 5,129 creative questions
(20,502 sub-questions) from seven subjects with level labels and a reproducible cleaning pipeline. On it we
benchmark eleven models under one leakage-safe protocol with cluster-bootstrap intervals: rules, TF-IDF
classifiers, recurrent networks, four fine-tuned transformers, a BERT–BiLSTM hybrid and a proposed
Stimulus-Aware Gated Transformer (SAGT). From the question alone BanglaBERT reaches 0.939 macro-F1. With slot
and stimulus all models reach 0.967–0.973, about one point above the slot template alone (0.962), and the best
recovers 57 % of the 3.8 % of items that depart from the template. We then ask whether the level depends on
the stimulus, using seven complementary analyses: held-out mutual information, V-usable information with
Shapley decomposition, transformer ablations with a placebo stimulus, a natural experiment on 1,502 matched
questions, cluster-robust regression on stimulus properties, counterfactual stimulus edits and attribution.
Once the question and its slot are known, the stimulus adds 0.38 % of the label entropy and improves no
model significantly; the same question under a different stimulus of the same subject keeps its human label
in 97.8 % of cases. The stimulus matters only for the C2-versus-C3 decision in slot গ, mainly in two subjects,
where the departures from the template follow subject-specific labelling conventions. SAGT's learned gate
admits the stimulus only for ঘ items, and its predictions are unchanged by any stimulus edit. The cognitive
level of a creative question is set by the question, not by its scenario.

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
   and is trained with an ordinal loss (Section 4.3). It matches the strongest transformers, and its gate
   gives a model-internal answer to the stimulus question (Section 5.4).
4. **A triangulated analysis of stimulus dependence** combining held-out mutual information, V-usable
   information with Shapley attribution (Xu et al., 2020; Ethayarajh et al., 2022), transformer
   ablations with a placebo stimulus, a natural experiment on matched questions, cluster-robust
   regression on stimulus properties, counterfactual stimulus interventions and Integrated Gradients
   (Sections 4.4 and 5.3–5.5).
5. **Findings**: the slot template alone explains 90 % of the label entropy and scores 0.962 macro-F1; once
   the question is known the stimulus adds 0.38 % of the label entropy and improves no model significantly;
   its influence is confined to the C2-versus-C3 decision in slot গ; and the residual departures from the
   template follow subject-specific annotation conventions rather than stimulus content.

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

## 7. Conclusion

We built SrijonBloom, a cleaned and documented dataset of 5,129 Bangla creative questions and 20,502
sub-questions from seven subjects, labelled with Bloom levels C1–C4. On it we benchmarked eleven models from
every family in the Bloom-classification literature under one leakage-safe protocol, and asked whether the
level of a sub-question depends on its উদ্দীপক.

**Models (RQ2).** From the question alone, BanglaBERT is the strongest classifier (0.939 macro-F1), ahead of
recurrent, classical and rule-based models and bangla-bert-base, and statistically tied with MuRIL, XLM-R
and the BanglaBERT–BiLSTM hybrid. With
slot and stimulus every model reaches 0.967–0.973, about one point above the slot template alone (0.962). The
remaining difficulty is concentrated in the 3.8 % of items that break the template, of which the best model
recovers 57 %, and in Bangladesh & Global Studies. Models transfer to an unseen subject with a loss of about
eight macro-F1 points from the question alone.

**The stimulus (RQ3–RQ5).** The cognitive level is determined by the question, its slot and its cognitive cue.
Once these are known, the stimulus adds 0.38 % of the label entropy, it does not improve any model
significantly, and a random stimulus from the same subject serves equally well overall. Human labels of the
same question under different stimuli of the same subject agree in 97.8 % of cases. The stimulus matters at
the margin: in slot গ, for the C2-versus-C3 decision, in two subjects, where a model does read the scenario
and a mismatched scenario misleads it. Even there, the departures from the template follow subject-specific
labelling conventions more than scenario content, and changes to the stimulus move a model's prediction
mostly back to the template level. A model given its own channel and gate for the stimulus learned to shut it
for every slot except ঘ and to ignore stimulus edits entirely.

**Answer to the motivating question.** Does the cognitive level depend on the উদ্দীপক? Almost not: by less than
half a percent of the label uncertainty once the question is known. It depends on the question type and its
position in the creative question, and the residual variation reflects how each subject labels its গ
questions. Changing the stimulus changes the level only rarely, only in গ, and mostly towards the template.

**Future work.** (1) A second, independent annotation of the template-breaking and গ items, to measure
agreement and to harmonise the subject conventions we found. (2) Seed-replicated training and larger
template-breaking samples, to narrow the intervals around the hardest items. (3) Controlled item writing, in
which teachers write several scenarios for one question and label each, to test stimulus effects with
human relabelling rather than model edits. (4) Extending the benchmark to C5–C6 and to other
scenario-based formats, where the scenario may carry more of the cognitive demand.

### Data and code availability

The cleaning pipeline, splits, all eleven models, the stimulus-effect analyses and the scripts that regenerate
every table and figure in this paper are released with the dataset (repository root `README.md`;
`scripts/run_all.sh` or `scripts/run_all.ps1`).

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

Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In *ICML 2017*, 1321–1330.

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
