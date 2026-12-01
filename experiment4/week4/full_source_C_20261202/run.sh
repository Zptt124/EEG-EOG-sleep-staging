#!/usr/bin/env bash
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
: "${EEG_PROJECT:?absolute project root containing the verified inputs}"
: "${EEG_RUN:?absolute local run directory}"
python=${1:-python}
cd "$(dirname "$0")"
"$python" -u train.py
"$python" -u evaluate.py
"$python" -u summarize.py
