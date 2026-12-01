#!/usr/bin/env bash
# 下载 C 11-30 用过的 HMC 原 50 条（本次只作开发试验），按官方 SHA256 校验
set -uo pipefail
D=$HOME/sleep_project/week6/tta_pilot; OUT=$HOME/sleep_project/week4/big/hmc_v11_raw_dev50
URL=https://physionet.org/files/hmc-sleep-staging/1.1
while read r; do for s in .edf _sleepscoring.edf _sleepscoring.txt; do echo "$r$s"; done; done < $D/meta/dev50_records.txt |
  xargs -P 4 -I{} sh -c 'f={}; [ -s '"$OUT"'/$f ] || wget -q -t 5 -c -O '"$OUT"'/$f '"$URL"'/recordings/$f || echo "DOWNLOAD FAILED $f"'
grep -E "recordings/($(paste -sd'|' $D/meta/dev50_records.txt))(\.edf|_sleepscoring)" $HOME/sleep_project/week6/hmc_audit/meta/SHA256SUMS.txt | sed 's#recordings/##' > $D/meta/dev50_SHA256SUMS.txt
cd $OUT && sha256sum --quiet -c $D/meta/dev50_SHA256SUMS.txt && echo "SHA256 OK ($(wc -l < $D/meta/dev50_SHA256SUMS.txt) files)"
echo "DOWNLOAD DONE $(date +%T)"
