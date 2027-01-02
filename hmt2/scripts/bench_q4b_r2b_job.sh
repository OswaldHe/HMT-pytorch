#!/bin/bash
#SBATCH --gpus=mi210:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# round 2: measured state of smaller inference settings on the v2.2 checkpoint (L4k_t8 measured 247-276 MB, over
# SWA-6K's 253 MB by up to 9%) -> pick one whose state stays within the round-1 matching rule (<= SWA-6K + 2%)
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
MIN_FREE_GIB=${MIN_FREE_GIB:-20} python hmt2/scripts/wait_gpus.py || exit 1
C=$HMT_WORK/ckpt
spec() { echo "hmt_v22_L$1_t$2={\"ckpt\": \"$C/q4b_hmt_v22\", \"mode\": \"hmt\", \"hmt\": {\"segment_len\": $1, \"episodic_topk\": $2}}"; }
python -m hmt2.bench_efficiency --out $HMT_WORK/results/efficiency/q4b_round2.json --lengths 8192 16384 32768 65536 131072 \
  --spec "$(spec 3584 8)" --spec "$(spec 3584 6)" --spec "$(spec 3072 8)" --spec "$(spec 4096 4)" 2>&1 | grep -vE "Warning|warn\("
