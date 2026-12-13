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
