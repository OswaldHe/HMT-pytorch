#!/bin/bash
#SBATCH --gpus=mi210:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# which tensors make up the measured persistent state (diagnostic; inference only)
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
MIN_FREE_GIB=${MIN_FREE_GIB:-20} python hmt2/scripts/wait_gpus.py 600 || exit 3
C=$HMT_WORK/ckpt
hs() { echo "$1={\"ckpt\": \"$C/q4b_hmt_v22\", \"mode\": \"hmt\", \"hmt\": {\"segment_len\": $2, \"episodic_topk\": $3}}"; }
python -m hmt2.state_breakdown --lengths 8192 131072 \
  --spec "swa6k={\"ckpt\": \"$C/q4b_swa6k_ft\", \"mode\": \"base\"}" \
  --spec "hmt_v22={\"ckpt\": \"$C/q4b_hmt_v22\", \"mode\": \"hmt\"}" \
  --spec "$(hs L4k_t8 4096 8)" --spec "$(hs L4096_t4 4096 4)" --spec "$(hs L3584_t8 3584 8)" 2>&1 | grep -E "BREAKDOWN|Error|error"
