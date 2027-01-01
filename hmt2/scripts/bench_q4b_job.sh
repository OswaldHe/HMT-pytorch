#!/bin/bash
#SBATCH --gpus=mi210:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# Measured state / latency for the Qwen3.5-4B pair (review #4: "memory-matched" must be measured, not estimated)
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
# state definition v2 (review #5): last-chunk hidden states excluded for every arm; keep the old file for the record
EF=$HMT_WORK/results/efficiency/q4b.json
[ -f $EF ] && [ ! -f ${EF%.json}_statedef1.json ] && mv $EF ${EF%.json}_statedef1.json
C=$HMT_WORK/ckpt
python -m hmt2.bench_efficiency --out $HMT_WORK/results/efficiency/q4b.json --lengths 8192 16384 32768 65536 131072 \
  --spec "swa8k={\"ckpt\": \"$C/q4b_swa8k_ft\", \"mode\": \"base\"}" \
  --spec "swa6k={\"ckpt\": \"$C/q4b_swa6k_ft\", \"mode\": \"base\"}" \
  --spec "hmt_v22={\"ckpt\": \"$C/q4b_hmt_v22\", \"mode\": \"hmt\"}" \
  --spec "hmt_v24={\"ckpt\": \"$C/q4b_hmt_v24\", \"mode\": \"hmt\"}" \
  --spec "full_attention={\"ckpt\": \"$C/q4b_base_ft\", \"mode\": \"base\"}" 2>&1 | grep -vE "Warning|warn\("
