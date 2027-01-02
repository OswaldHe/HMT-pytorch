#!/bin/bash
#SBATCH --gpus=mi210:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# Measured state / latency for the Qwen3.5-4B pair (review #4: "memory-matched" must be measured, not estimated)
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
# round 2: state of the inference-only L4k_t8 setting on the v2.2 checkpoint vs v2.2 and SWA-6K
EF=$HMT_WORK/results/efficiency/q4b_round2.json
C=$HMT_WORK/ckpt
python -m hmt2.bench_efficiency --out $HMT_WORK/results/efficiency/q4b_round2.json --lengths 8192 16384 32768 65536 131072 \
  --spec "swa6k={\"ckpt\": \"$C/q4b_swa6k_ft\", \"mode\": \"base\"}" \
  --spec "hmt_v22={\"ckpt\": \"$C/q4b_hmt_v22\", \"mode\": \"hmt\"}" \
  --spec "hmt_v22_L4k_t8={\"ckpt\": \"$C/q4b_hmt_v22\", \"mode\": \"hmt\", \"hmt\": {\"segment_len\": 4096, \"episodic_topk\": 8}}" 2>&1 | grep -vE "Warning|warn\("
