# Reproduce the whole study end-to-end (Windows PowerShell).
#
#   .\scripts\run_all.ps1                 # full run
#   .\scripts\run_all.ps1 -Quick          # smoke test on a subsample
#   .\scripts\run_all.ps1 -SkipGpu        # only CPU models and analyses
#   .\scripts\run_all.ps1 -Python C:\path\to\venv\Scripts\python.exe
#
# Checkpoints / prediction caches go to $env:BLOOM_ARTIFACTS_DIR (default .\artifacts).
# Tip: keep artifacts outside OneDrive/Dropbox, e.g.
#   $env:BLOOM_ARTIFACTS_DIR = "$HOME\bangla-bloom-artifacts"
param(
    [switch]$Quick,
    [switch]$SkipGpu,
    [string]$Python = "python"
)
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$env:PYTHONIOENCODING = "utf-8"
$env:USE_TF = "0"
$env:TRANSFORMERS_NO_TF = "1"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
New-Item -ItemType Directory -Force logs | Out-Null
$extra = @()
if ($Quick) { $extra = @("--quick") }

function Invoke-Step([string]$name, [string[]]$pyArgs) {
    Write-Host ""
    Write-Host ("=== [{0}] {1}" -f (Get-Date -Format HH:mm:ss), $name)
    & $Python @pyArgs
    if ($LASTEXITCODE -ne 0) { throw "step failed: $name" }
}

Invoke-Step "1/5 preprocessing" @("-m", "preprocessing.pipeline")
Invoke-Step "2/5 dataset EDA" @("-m", "dataset.eda")

$cpuModels = @("m01_rule_based_question_type", "m02_tfidf_linear_svm", "m03_bloom_verb_weighted_logreg")
$gpuModels = @("m06_banglabert", "m11_stimulus_aware_gated_transformer", "m07_bangla_bert_base", "m08_muril",
               "m09_xlm_roberta", "m10_banglabert_bilstm_hybrid", "m04_bilstm_attention", "m05_am_bigru_cnn")
$models = $cpuModels
if (-not $SkipGpu) { $models += $gpuModels }
foreach ($m in $models) {
    Invoke-Step "3/5 model $m" (@("-m", "modeling.$m.train") + $extra)
}

if ($SkipGpu) {
    Invoke-Step "4/5 stimulus-effect study" @("-m", "analysis.stimulus_effect.run_all", "--cpu-only")
} else {
    Invoke-Step "4/5 stimulus-effect study" @("-m", "analysis.stimulus_effect.run_all")
}
Invoke-Step "5/5 model comparison" @("-m", "evaluation.compare_models")
Write-Host ""
Write-Host "done. Start with README.md, evaluation\report\MODEL_COMPARISON.md and analysis\stimulus_effect\report\STIMULUS_EFFECT_REPORT.md"
