#!/bin/bash
#SBATCH --gpus=mi210:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# Measured state / latency for the Qwen3.5-4B pair (review #4: "memory-matched" must be measured, not estimated)
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
C=$HMT_WORK/ckpt
python -m hmt2.bench_efficiency --out $HMT_WORK/results/efficiency/q4b.json --lengths 8192 16384 32768 65536 131072 \
  --spec "swa8k={\"ckpt\": \"$C/q4b_swa8k_ft\", \"mode\": \"base\"}" \
  --spec "hmt_v22={\"ckpt\": \"$C/q4b_hmt_v22\", \"mode\": \"hmt\"}" 2>&1 | grep -vE "Warning|warn\("
