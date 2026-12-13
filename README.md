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

<!-- KEY-FINDINGS -->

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

<!-- RESULTS-OVERVIEW -->

## Authors

Ilteza Rahman, Maeesha Ishrat (investigators) and Arafatul Islam Asif (supervisor), Department of Computer
Science & Engineering, Metropolitan University, Sylhet.
