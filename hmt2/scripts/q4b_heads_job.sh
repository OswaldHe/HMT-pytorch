#!/bin/bash
#SBATCH --gpus=mi210:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# Probe-head selection for Qwen3.5-4B by the pre-registered rule (training-distribution synthetic val only)
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
set -eo pipefail
python -m hmt2.tests.test_q4b_lora 2>&1 | grep -vE "Warning|warn|falling back|deprecated"
python -m hmt2.analyze_heads --backbone Qwen/Qwen3.5-4B-Base --layers 8 --sets synth_16k synth_32k \
  --val $HMT_WORK/data/train/Qwen__Qwen3.5-0.8B-Base_L16384/val.pkl \
  --hmt '{"carry_state": true, "carry_clean": true, "num_mem": 8, "mem_norm": true, "recall_norm": true, "query_full": true, "episodic_neighbors": 1, "episodic_merge": true}' \
  --out $HMT_WORK/results/probe_heads_q4b.json
