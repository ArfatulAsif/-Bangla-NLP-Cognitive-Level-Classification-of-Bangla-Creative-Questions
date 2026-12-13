#!/usr/bin/env bash
# Reproduce the whole study end-to-end (Linux / macOS / Git-Bash).
#
#   bash scripts/run_all.sh            # full run
#   QUICK=1 bash scripts/run_all.sh    # smoke test on a subsample (minutes)
#   SKIP_GPU=1 bash scripts/run_all.sh # only CPU models and analyses
#
# Checkpoints / prediction caches go to $BLOOM_ARTIFACTS_DIR (default ./artifacts).
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PYTHON:-python}
export PYTHONIOENCODING=utf-8 USE_TF=0 TRANSFORMERS_NO_TF=1 HF_HUB_DISABLE_SYMLINKS_WARNING=1
EXTRA=""
[[ "${QUICK:-0}" == "1" ]] && EXTRA="--quick"
mkdir -p logs

step() { echo; echo "=== [$(date +%H:%M:%S)] $*"; }

step "1/5 preprocessing"
$PY -m preprocessing.pipeline
step "2/5 dataset EDA"
$PY -m dataset.eda

step "3/5 models"
CPU_MODELS="m01_rule_based_question_type m02_tfidf_linear_svm m03_bloom_verb_weighted_logreg"
GPU_MODELS="m06_banglabert m11_stimulus_aware_gated_transformer m07_bangla_bert_base m08_muril m09_xlm_roberta m10_banglabert_bilstm_hybrid m04_bilstm_attention m05_am_bigru_cnn"
for m in $CPU_MODELS; do
  echo "--- $m"; $PY -m modeling.$m.train $EXTRA 2>&1 | tee logs/$m.log
done
if [[ "${SKIP_GPU:-0}" != "1" ]]; then
  for m in $GPU_MODELS; do
    echo "--- $m"; $PY -m modeling.$m.train $EXTRA 2>&1 | tee logs/$m.log
  done
fi

step "4/5 stimulus-effect study"
if [[ "${SKIP_GPU:-0}" == "1" ]]; then
  $PY -m analysis.stimulus_effect.run_all --cpu-only
else
  $PY -m analysis.stimulus_effect.run_all
fi

step "5/5 model comparison"
$PY -m evaluation.compare_models
echo; echo "done. Start with README.md, evaluation/report/MODEL_COMPARISON.md and"
echo "analysis/stimulus_effect/report/STIMULUS_EFFECT_REPORT.md"
