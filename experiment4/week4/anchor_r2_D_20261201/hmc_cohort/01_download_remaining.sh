#!/usr/bin/env bash
# 下载 HMC v1.1 中 C 原 50 条以外的全部记录（EDF + 两种分期文件），按官方 SHA256 校验
set -uo pipefail
D=$HOME/sleep_project/week6/hmc_audit
OUT=$HOME/sleep_project/week4/big/hmc_v11_raw
URL=https://physionet.org/files/hmc-sleep-staging/1.1
mkdir -p $OUT
python3 - <<PY > $D/meta/remaining_records.txt
import json
orig={r.split('/')[-1][:-4] for r in json.load(open("$D/meta/c_hmc_sample_original50.json"))["records"]}
recs=sorted({l.strip().split('/')[-1][:5] for l in open("$D/meta/RECORDS") if l.strip()})
print("\n".join(r for r in recs if r not in orig))
PY
echo "remaining records: $(wc -l < $D/meta/remaining_records.txt)"
while read r; do for s in .edf _sleepscoring.edf _sleepscoring.txt; do echo "$r$s"; done; done < $D/meta/remaining_records.txt |
  xargs -P 4 -I{} sh -c 'f={}; [ -s '"$OUT"'/$f ] || wget -q -t 5 -c -O '"$OUT"'/$f '"$URL"'/recordings/$f || echo "DOWNLOAD FAILED $f"'
cd $OUT && grep -F -f <(sed 's/$/./' $D/meta/remaining_records.txt) $D/meta/SHA256SUMS.txt | sed 's#recordings/##' > $D/meta/remaining_SHA256SUMS.txt
echo "files expected: $(wc -l < $D/meta/remaining_SHA256SUMS.txt), present: $(ls $OUT | wc -l)"
if sha256sum --quiet -c $D/meta/remaining_SHA256SUMS.txt; then echo "SHA256 ALL OK"; else echo "ERROR: SHA256 mismatch"; fi
echo "DOWNLOAD DONE $(date +%T)"
