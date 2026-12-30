#!/bin/bash
#SBATCH --gpus=mi210:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
C=$HMT_WORK/ckpt
python -m hmt2.bench_efficiency --out $HMT_WORK/results/efficiency/qwen08.json --lengths 8192 16384 32768 65536 131072 262144 \
  --spec "full_attention={\"ckpt\": \"$C/q08_base_ft\", \"mode\": \"base\"}" \
  --spec "hmt_faithful={\"ckpt\": \"$C/q08_hmt_faithful_L2k\", \"mode\": \"hmt\"}" \
  --spec "hmt_v2={\"ckpt\": \"$C/${V2:-q08_hmt_v2c_L2k}\", \"mode\": \"hmt\"}"
