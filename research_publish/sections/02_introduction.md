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
