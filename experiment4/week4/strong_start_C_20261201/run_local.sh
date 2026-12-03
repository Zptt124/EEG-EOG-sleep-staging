#!/usr/bin/env bash
set -euo pipefail

workspace=${1:?workspace root}
python=${2:?torch Python executable}
out=${3:?local run directory}
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
vendor="$workspace/experiment3/vendor"
source_signals=$(find "$vendor/experiment1-review" -type f -name SC4001.npz -print -quit)
export EEGDM_VENDOR="$vendor/EEGDM"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
assets="$workspace/output/whole_night_anchor_c_20261201"
b="$assets/b/experiment4/anchor_night_b_20261130"
extract=("$python" -u "$here/extract.py"
    --src "$workspace/tmp/github-archived-extractor-76779eac/experiment4/week4/src"
    --split "$workspace/tmp/github-d-selection-supplement-20261129/manifests/split_subjects.csv"
    --sleep-edf "$(dirname "$source_signals")"
    --checkpoint "$workspace/output/budget_external_ying/ckpt_step30000.pt"
    --hmc "$workspace/output/sleep_edf_hmc_confirmation_20261130/raw"
    --raw-cache "$workspace/output/sleep_edf_hmc_confirmation_20261130/features"
    --out "$out/features")
score=("$python" -u "$here/evaluate.py"
    --feats "$out/features" --base "$assets/assets/base_models/base"
    --engine "$b/04_calibrate.py" --anchors "$b/inputs/anchor_blocks.csv"
    --replay "$assets/assets/replay_index.csv.gz"
    --w6 "$workspace/experiment3/deliveries/d-w6-shared-cache-v01-20261126/full"
    --out "$out/results")
if [[ ${4:-} = smoke ]]; then
    smoke=SN002,SN013,SN015,SN086
    "${extract[@]}" --records "$smoke"
    "${score[@]}" --records "$smoke" --rosters 1
else
    "${extract[@]}"
    "${score[@]}"
    "$python" "$here/check_raw.py" "$out/results"
    "$python" "$here/summarize.py" --features "$out/features" --results "$out/results"
fi
