#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
run=output/isruc_sleep_edf_external_20261129
python=/opt/eegdm/venv/bin/python
"$python" -u "$run/train_external.py"
exec "$python" -u "$run/score_external.py"
