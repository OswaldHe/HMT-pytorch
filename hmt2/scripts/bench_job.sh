#!/bin/bash
#SBATCH --gpus=mi210:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
# state definition v2 (review #5): last-chunk hidden states excluded for every arm; keep the old file for the record
EF=$HMT_WORK/results/efficiency/qwen08.json
[ -f $EF ] && [ ! -f ${EF%.json}_statedef1.json ] && mv $EF ${EF%.json}_statedef1.json
C=$HMT_WORK/ckpt
python -m hmt2.bench_efficiency ${SPECS_ONLY:+} --out $HMT_WORK/results/efficiency/qwen08.json --lengths 8192 16384 32768 65536 131072 262144 \
  --spec "full_attention={\"ckpt\": \"$C/q08_base_ft\", \"mode\": \"base\"}" \
  --spec "swa2k={\"ckpt\": \"$C/q08_swa2k_ft\", \"mode\": \"base\"}" \
  --spec "swa8k={\"ckpt\": \"$C/q08_swa8k_ft\", \"mode\": \"base\"}" \
  --spec "swa16k={\"ckpt\": \"$C/q08_base_ft\", \"mode\": \"base\", \"swa_window\": 16384}" \
  --spec "hmt_faithful={\"ckpt\": \"$C/q08_hmt_faithful_L2k\", \"mode\": \"hmt\"}" \
  --spec "hmt_v22={\"ckpt\": \"$C/q08_hmt_v22_L2k\", \"mode\": \"hmt\"}" \
  --spec "hmt_v22_lite={\"ckpt\": \"$C/q08_hmt_v22_L2k\", \"mode\": \"hmt\", \"hmt\": {\"episodic_attn_heads\": \"3:1,5:1\", \"episodic_topk\": 12}}"
