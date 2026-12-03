#!/usr/bin/env bash
set -euo pipefail

project=$1
work=$2
python_bin=$3
archive=$4
vendor=$5
checkpoint=$6
adapter=$7
code=$(cd -- "$(dirname -- "$0")" && pwd)
export EEG_PROJECT="$project" EEG_RUN="$project/output/c_full_source_20261202"
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$code"

for cohort in dodh dodo; do
    until [[ -f "$work/input/$cohort.verified" ]]; do sleep 30; done
    date --iso-8601=seconds
    echo "Beginning blind audit for $cohort"
    "$python_bin" -u prepare.py --audit --cohort "$cohort" --input "$work/input" --work "$work"
    "$python_bin" -u prepare.py --cohort "$cohort" --input "$work/input" --work "$work" \
        --archive "$archive" --vendor "$vendor" --checkpoint "$checkpoint" --adapter "$adapter"
done

date --iso-8601=seconds
echo "Blind audit and feature extraction complete"
"$python_bin" -u lock.py "$work" "$checkpoint" "$adapter"
date --iso-8601=seconds
echo "Formal scoring started"
"$python_bin" -u run.py --input "$work/input" --work "$work" --lock "$work/input_lock.json"
"$python_bin" -u report.py "$work" "$work/results.json"
date --iso-8601=seconds
echo "Formal scoring and aggregate report complete"
