# Downloads the public S6E11 OOF/test prediction banks used by collect_public.py into .\public\<name>\
# Needs the Kaggle CLI (pip install kaggle) and a Kaggle API token in ~\.kaggle\.
# Downloaded files are third-party data: collect_public.py only loads .npy/.npz/.csv with allow_pickle=False.
$kaggle = (Get-Command kaggle -ErrorAction SilentlyContinue).Source
if (-not $kaggle) { throw "kaggle CLI not found on PATH (pip install kaggle)" }
Set-Location $PSScriptRoot
$sets = [ordered]@{
    'oof-bank'   = 'goodpjw2008/s6e11-oof-bank'
    'q17'        = 'amanatar/s6e11-rank1-q17-meta-bundle'
    'gpt2'       = 'masayakawamata/s6e11-gpt2-target-first-oof'
    'megayak-lm' = 'megayak/s6e11-target-first-lm'
    'weni'       = 'wenimohamed/s6e11-diverse-bpe-realmlp-tabm-oof-pack'
    'math17'     = 'mathsonchain/s6e11-fraud-oof-test-17-single-models'
    'busya33'    = 'busyaprime/s6e11-33-own-members'
    'lm-seed7'   = 'goodpjw2008/s6e11-compact-lm-seed7'
    'gpt2-2026'  = 'goodpjw2008/s6e11-target-first-gpt2-seed-2026'
}
foreach ($k in $sets.Keys) {
    Write-Host "=== $($sets[$k]) -> public\$k"
    & $kaggle datasets download -d $sets[$k] -p "public\$k" --unzip
}
