# SrijonBloom — Does the Stimulus Matter?

### A Multi-Subject Benchmark and Stimulus-Aware Transformers for Bloom-Level Classification of Bangla Creative (Srijonshil) Questions

Bangladesh's NCTB examinations use **সৃজনশীল প্রশ্ন (creative questions)**: an **উদ্দীপক (stimulus)** —
a scenario, passage, poem or table — followed by four sub-questions **ক খ গ ঘ** that are meant to test the
Bloom levels **C1 knowledge, C2 comprehension, C3 application and C4 higher-order skills**. This repository
contains the complete research pipeline for classifying every sub-question into C1–C4 automatically. It
covers the dataset, the Bangla text preprocessing, eleven models from rules to transformers, a proposed
stimulus-aware model, and a dedicated study of **whether and how the cognitive level depends on the
stimulus**.

> Refined from the original proposal title *“A Domain-Specific Dataset and Transformer Framework for Cognitive
> Level Classification of Bangla Srijonshil Questions”*: the data showed that the most important open question
> is the role of the উদ্দীপক, so it is now part of the title and of the research questions (RQ4, RQ5).

## Research questions

| | question | where answered |
|---|---|---|
| RQ1 | How can Srijonshil questions and their উদ্দীপক be structured, cleaned and annotated for Bloom-level classification? | [`dataset/`](dataset/), [`preprocessing/`](preprocessing/) |
| RQ2 | Which models classify sub-questions best — overall, per subject, and on unseen subjects? | [`modeling/`](modeling/), [`evaluation/`](evaluation/) |
| RQ3 | How does including or excluding the উদ্দীপক change performance? | every model report (`q` vs `sq` settings), [`analysis/stimulus_effect/`](analysis/stimulus_effect/) |
| RQ4 | Does the level depend on the উদ্দীপক — by how much — or only on the question type (কে?, কেন?, ব্যাখ্যা করো …)? | [`analysis/stimulus_effect/`](analysis/stimulus_effect/) |
| RQ5 | How do changes in the উদ্দীপক drive changes in the cognitive level? | [`analysis/stimulus_effect/`](analysis/stimulus_effect/) |

## Key findings

* **The question decides the level, not the stimulus.** Once the sub-question and its slot (ক/খ/গ/ঘ) are
  known, the উদ্দীপক adds **0.38 % of the label uncertainty** (V-usable information, 95 % CI 0.09–0.63 %). It
  improves no model significantly, and a random stimulus from the same subject works as well overall.
* **Humans agree.** The same question under a different stimulus of the same subject keeps its label in
  **97.8 %** of 1,446 matched pairs, and how different the two stimuli are makes no difference (p = 0.47).
* **Where the stimulus matters:** only for the C2-vs-C3 decision in slot **গ**, mainly in Bangladesh & Global
  Studies and Business Studies. There the departures from the template follow each subject's labelling
  convention (for example, গ items phrased *ব্যাখ্যা করো* are C2 in 41–46 % of BGS items, almost never
  elsewhere), not the stimulus content.
* **Models.** From the question alone **BanglaBERT** is best (0.939 macro-F1). With slot and stimulus all ten
  trained models reach 0.967–0.973, only about one point above the slot template alone (0.962). The informative
  measure is accuracy on the 3.8 % of items that break the template: BanglaBERT recovers 57 %, classical
  models 23–33 %.
* **The proposed stimulus-gated model (SAGT)** matches the best transformers (0.971), and its gate shows what
  it learned: it opens only for ঘ items and its predictions are unchanged by any stimulus edit.


## Dataset

**5,129 creative questions → 20,502 labelled sub-questions**, seven subjects, classes 6 – HSC, collected from
NCTB textbooks, guidebooks, school tests and SSC/HSC board papers ([datasheet](dataset/README.md)).

| subject | creative questions | sub-questions | non-canonical* |
|---|---:|---:|---:|
| Bangladesh & Global Studies | 1,022 | 4,087 | 13.3 % |
| Bangla 1st Paper | 2,163 | 8,643 | 0.2 % |
| Business Studies (Entrepreneurship, BOM, Finance & Banking) | 1,331 | 5,323 | 4.8 % |
| Civics & Good Governance | 366 | 1,462 | 0.8 % |
| Home Science & Work-Life Education | 69 | 276 | 0.0 % |
| Agriculture Studies | 46 | 184 | 0.0 % |
| Islamic Studies | 132 | 527 | 0.0 % |
| **Total** | **5,129** | **20,502** | **4.0 %** |

\* sub-questions whose level differs from the template level of their slot (ক→C1, খ→C2, গ→C3, ঘ→C4).
Labels are balanced (C1 25.8 %, C2 27.5 %, C3 21.8 %, C4 24.9 %). The template alone predicts 96 % of labels,
so every report also gives accuracy on the non-canonical items.

## Repository structure

```
├── dataset/                 raw workbook, processed CSVs, leakage-safe splits, audit trail, EDA report
├── preprocessing/           Bangla NLP pipeline: loading, cleaning, Unicode normalisation, tokenisation,
│                            label verification, de-duplication, cue extraction, features, splitting
├── modeling/
│   ├── common/              shared experiment engine, metrics, plots, data views, trainers
│   ├── m01 … m11/           one folder per model: README (method), model.py, train.py, report/
├── analysis/stimulus_effect/  7-method study of the stimulus (information theory, ablations,
│                            natural experiment, regression, counterfactuals, attribution)
├── evaluation/              cross-model leaderboard, significance tests, per-subject and LOSO comparison
├── inference/predict.py     predict C1–C4 for new creative questions
├── research_publish/        the research paper (PAPER.md) with figures
├── research/                proposal and literature review (input documents)
├── scripts/                 run_all.sh / run_all.ps1 — reproduce everything
├── tests/                   unit tests for preprocessing and data invariants
├── utils/                   paths, constants, plotting style, I/O helpers
└── requirements.txt
```

## How to run

### 1. Environment

Python 3.9–3.11 and, for the transformer models, an NVIDIA GPU (all results were produced on a 4 GB RTX 3050).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # pick the build for your CUDA
pip install -r requirements.txt
```

Recommended environment variables:

```bash
export PYTHONIOENCODING=utf-8                       # Bangla in console output (Windows)
export BLOOM_ARTIFACTS_DIR=$HOME/bangla-bloom-artifacts   # checkpoints & prediction caches (keep outside OneDrive/Dropbox)
```

### 2. Reproduce everything

```bash
bash scripts/run_all.sh                 # Linux / macOS / Git-Bash
.\scripts\run_all.ps1                   # Windows PowerShell
QUICK=1 bash scripts/run_all.sh         # smoke test on a subsample (minutes)
SKIP_GPU=1 bash scripts/run_all.sh      # CPU-only parts
```

### 3. Or step by step

```bash
python -m preprocessing.pipeline                       # raw xlsx -> dataset/processed (+ report)
python -m dataset.eda                                  # dataset/report/DATASET_REPORT.md
python -m modeling.m02_tfidf_linear_svm.train          # any model: modeling.<folder>.train
python -m modeling.m06_banglabert.train --quick        # fast smoke test of one model
python -m analysis.stimulus_effect.run_all             # the stimulus study (+ integrated report)
python -m evaluation.compare_models                    # leaderboard and significance tests
python -m research_publish.build_paper                 # assemble the paper with figures
python -m pytest tests -q                              # unit tests
```

Every training script accepts `--settings`, `--scopes`, `--seeds`, `--quick`, `--force` and `--report-only`;
predictions are cached, so re-running a script only rebuilds its report.

### 4. Classify new questions

```bash
python -m inference.predict --stimulus "<উদ্দীপক>" --ka "<ক>" --kha "<খ>" --ga "<গ>" --gha "<ঘ>"
python -m inference.predict --input questions.csv --output predictions.csv   # columns: stimulus, ka, kha, ga, gha
python -m inference.predict --model sagt ...    # proposed model; also prints the stimulus gate
python -m inference.predict --model rule ...    # no checkpoint needed
```

The output gives, per sub-question, the predicted level, class probabilities, the template level of the slot,
a flag when the prediction departs from the template, and the detected question type.

## Reports

| report | content |
|---|---|
| [`dataset/report/DATASET_REPORT.md`](dataset/report/DATASET_REPORT.md) | subject sizes, label distributions, slot structure, classes, sources, lengths, question types |
| [`preprocessing/report/PREPROCESSING_REPORT.md`](preprocessing/report/PREPROCESSING_REPORT.md) | record accounting, label audit, normalisation statistics, tokenizer `[UNK]` audit, splits |
| `modeling/mXX_*/report/REPORT.md` | per model: training report (hyper-parameters, curves, time), testing report (metrics with CIs, confusion matrices, per-class F1, calibration), per-subject and leave-one-subject-out results |
| [`evaluation/report/MODEL_COMPARISON.md`](evaluation/report/MODEL_COMPARISON.md) | leaderboard for every input setting, significance tests, per-subject heatmaps, LOSO generalisation |
| [`analysis/stimulus_effect/report/STIMULUS_EFFECT_REPORT.md`](analysis/stimulus_effect/report/STIMULUS_EFFECT_REPORT.md) | the answer to “does the level depend on the উদ্দীপক, and how do changes in it change the level?” |
| [`research_publish/PAPER.md`](research_publish/PAPER.md) | full paper: abstract, introduction, related work, dataset, methodology, results, discussion, conclusion |

### Results at a glance

| model | question only (`q`) macro-F1 | all inputs (`sq_slot`) macro-F1 | template-breaking items correct (`sq_slot`) |
|---|---|---|---|
| slot template rule (ক→C1 … ঘ→C4) | — | 0.962 | 0 % |
| M1 rule-based question type | 0.860 | — | — |
| M2 TF-IDF + linear SVM | 0.920 | 0.968 | 23 % |
| M3 Bloom-verb-weighted LR | 0.922 | 0.970 | 32 % |
| M4 concatenated BiLSTM-attention | 0.927 | 0.969 | 37 % |
| M5 AM-BiGRU-CNN | 0.927 | 0.969 | 38 % |
| **M6 BanglaBERT** | **0.939** | 0.972 | **57 %** |
| M7 bangla-bert-base | 0.923 | 0.967 | 39 % |
| M8 MuRIL | 0.935 | 0.971 | 53 % |
| M9 XLM-RoBERTa | 0.936 | 0.970 | 28 % |
| M10 BanglaBERT + BiLSTM | 0.939 | **0.973** | 47 % |
| M11 SAGT (proposed) | 0.938 (`sq`) | 0.971 | 47 % |

Test split: 3,088 sub-questions from 772 creative questions; 117 template-breaking items. Confidence
intervals, significance tests, per-subject and leave-one-subject-out results are in
[`evaluation/report/MODEL_COMPARISON.md`](evaluation/report/MODEL_COMPARISON.md).

| what was measured | result |
|---|---|
| label entropy explained by the slot alone / question type alone | 90.4 % / 67.6 % |
| Shapley share of usable information: slot · question wording · question form · stimulus · metadata | 36.6 · 28.4 · 23.9 · 5.6 · 1.3 % of H(Y) |
| stimulus information given slot + question (logistic regression) | 0.0075 bits = 0.38 % of H(Y) |
| BanglaBERT macro-F1, question + slot → + stimulus | 0.971 → 0.972 (p = 0.60) |
| true stimulus vs random same-subject stimulus (BanglaBERT) | 0.972 vs 0.971 (p = 0.71); on template-breaking items 27 vs 6 items (p = 0.0003) |
| BanglaBERT predictions changed by removing / swapping the stimulus | 1.7 % / 1.9–2.4 % overall; 5–8 % in slot গ; 0 % in ক and ঘ |
| matched questions with a different label (same subject / different subject) | 2.2 % / 37.5 % |
| leave-one-subject-out, question only (BanglaBERT) | 0.862 macro-F1 (in-distribution 0.939) |


## Authors

Ilteza Rahman, Maeesha Ishrat (investigators) and Arafatul Islam Asif (supervisor), Department of Computer
Science & Engineering, Metropolitan University, Sylhet.
