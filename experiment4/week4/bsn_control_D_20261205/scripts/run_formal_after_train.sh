#!/bin/bash
# 等 01 号训练写出 receipt.json 后再开正式运行（同一时间 GPU 上只跑一个任务）
R=$HOME/sleep_project/week4/big/bsn_control/full_source_heads/receipt.json
while [ ! -f "$R" ]; do sleep 60; done
source ~/miniforge3/etc/profile.d/conda.sh && conda activate eegdm
cd $HOME/sleep_project/week6/bsn_control
python -u 03_bsn_control.py --out $HOME/sleep_project/week4/big/bsn_control/formal
