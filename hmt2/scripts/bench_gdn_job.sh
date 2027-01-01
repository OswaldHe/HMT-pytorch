#!/bin/bash
#SBATCH --gpus=mi210:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# Inference cost of HMT v2.2 on an SSM vs the SSM itself (GDN-1.3B): latency and persistent state vs context length
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
# state definition v2 (review #5): last-chunk hidden states excluded for every arm; keep the old file for the record
EF=$HMT_WORK/results/efficiency/gdn.json
[ -f $EF ] && [ ! -f ${EF%.json}_statedef1.json ] && mv $EF ${EF%.json}_statedef1.json
C=$HMT_WORK/ckpt
python -m hmt2.bench_efficiency --out $HMT_WORK/results/efficiency/gdn.json \
  --spec "gdn={\"ckpt\": \"$C/gdn_base_ft\", \"mode\": \"base\"}" \
  --spec "gdn_hmt_v22={\"ckpt\": \"$C/gdn_hmt_v22\", \"mode\": \"hmt\"}" 2>&1 | grep -vE "Warning|warn\("
