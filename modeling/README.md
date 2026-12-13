# Modeling

Eleven classifiers, from a rule-based baseline to a proposed stimulus-aware transformer, all trained and
evaluated by **one shared experiment engine** (`common/experiment.py`) so that their numbers are directly
comparable.

| folder | model | family | literature basis |
|---|---|---|---|
| [`m01_rule_based_question_type`](m01_rule_based_question_type/) | Rule-based question-type classifier | rules | Bloom action-verb rules (Haris & Omar 2012; Jayakodi et al. 2015) |
| [`m02_tfidf_linear_svm`](m02_tfidf_linear_svm/) | TF-IDF + linear SVM | classical ML | Yahya & Osman (2011); Osman & Yahya (2016) |
| [`m03_bloom_verb_weighted_logreg`](m03_bloom_verb_weighted_logreg/) | Bloom-verb-weighted TF-IDF + logistic regression | classical ML | Gani et al. (2024), ETFPOS-IDF |
| [`m04_bilstm_attention`](m04_bilstm_attention/) | Concatenated BiLSTM + attention (word2vec) | RNN | Hossain et al. (2025) |
| [`m05_am_bigru_cnn`](m05_am_bigru_cnn/) | AM-BiGRU-CNN (word2vec) | RNN + CNN | Cheng et al. (2021) |
| [`m06_banglabert`](m06_banglabert/) | BanglaBERT cross-encoder | transformer | Bhattacharjee et al. (2022) |
| [`m07_bangla_bert_base`](m07_bangla_bert_base/) | Bangla-BERT-base | transformer | Sarker (2020); Ghosh & Senapati (2021) |
| [`m08_muril`](m08_muril/) | MuRIL | multilingual transformer | Khanuja et al. (2021) |
| [`m09_xlm_roberta`](m09_xlm_roberta/) | XLM-RoBERTa-base | multilingual transformer | Conneau et al. (2020) |
| [`m10_banglabert_bilstm_hybrid`](m10_banglabert_bilstm_hybrid/) | BanglaBERT + BiLSTM-attention head | hybrid | Banujan et al. (2023); Hossain et al. (2025) |
| [`m11_stimulus_aware_gated_transformer`](m11_stimulus_aware_gated_transformer/) | **SAGT** (proposed) | transformer | this work |

## Input settings

Every model is evaluated on one or more *views* of a sub-question, so that the contribution of each input is
measured, not assumed (proposal RQ3, and the stimulus questions RQ4/RQ5):

| setting | question | slot (ক/খ/গ/ঘ) | উদ্দীপক (stimulus) |
|---|:-:|:-:|:-:|
| `slot` | | ✔ | |
| `q` | ✔ | | |
| `q_slot` | ✔ | ✔ | |
| `sq` | ✔ | | ✔ |
| `sq_slot` | ✔ | ✔ | ✔ |
| `s_slot` *(ablation only)* | | ✔ | ✔ |
| `shufs_q`, `shufs_q_slot` *(placebo)* | ✔ | (✔) | random stimulus of the same subject |

For transformers the slot is given as text (`ক) <question>`), for classical models as a one-hot feature.

## Evaluation protocol (identical for all models)

* **Split.** 70 / 15 / 15 % by *creative question*, with near-duplicate stimuli (character TF-IDF cosine ≥ 0.85)
  grouped and kept on one side (`StratifiedGroupKFold`, stratified by subject × presence of a non-canonical
  item). Test = 3,088 sub-questions from 772 creative questions.
* **Scopes.**
  * `combined` — one model on all seven subjects (the main result);
  * `per_subject` — evaluation of the combined model on each subject's test items, **and** subject-specific
    models trained only on that subject (where it has enough training data);
  * `loso` — leave-one-subject-out: train on six subjects, test on all items of the seventh.
* **Metrics.** Accuracy, macro-/weighted-F1, macro precision/recall, MCC, Cohen's κ, quadratic-weighted κ
  (levels are ordinal), mean absolute level error, log-loss, expected calibration error, per-class F1, and
  **non-canonical accuracy** (the ~4 % of items whose level departs from the slot template).
* **Uncertainty.** 95 % cluster-bootstrap CIs (1,000 resamples of creative questions); paired exact McNemar
  tests in `evaluation/`.
* **Model selection** uses the validation split only (early stopping on validation macro-F1 for neural
  models; grid search for classical models). The test split is touched once.

## Outputs of every model

```
mXX_<name>/
├── README.md                 working procedure + auto-injected results
├── model.py / train.py       implementation
└── report/
    ├── REPORT.md             training report + testing report (per setting, per subject, LOSO)
    ├── summary.json          machine-readable results (read by evaluation/compare_models.py)
    ├── results_*.csv         combined / per-subject / LOSO metric tables
    ├── predictions/          per-item test predictions with class probabilities
    └── figures/              confusion matrices, per-class F1, training curves, reliability diagrams, …
```

## Running

```bash
python -m modeling.m02_tfidf_linear_svm.train            # full run
python -m modeling.m06_banglabert.train --quick          # smoke test on a subsample
python -m modeling.m06_banglabert.train --settings q sq_slot --scopes combined
python -m modeling.m06_banglabert.train --report-only    # rebuild the report from cached predictions
```

Common flags: `--settings`, `--scopes`, `--seeds`, `--quick`, `--force` (ignore the prediction cache),
`--report-only`. Fine-tuned checkpoints and cached predictions are written to `$BLOOM_ARTIFACTS_DIR`
(default `./artifacts`).

Hardware used for the reported results: one NVIDIA RTX 3050 (4 GB). Mixed-precision training, dynamic padding
with length-grouped batches, batch size 16 for stimulus+question pairs; MuRIL and XLM-R train with frozen word
embeddings to fit their 197k/250k-token vocabularies in 4 GB.
