#!/bin/bash
#SBATCH --gpus=mi210:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# Diagnostic (RULER *dev* split, seed 42; never the test splits): why is GDN+HMT v2.2 ~3 points below GDN at 4K?
# Inference-only variants of the trained gdn_hmt_v22 checkpoint + the GDN baseline, 4K/8K, 25 samples/task.
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
TOK=m-a-p/1.3B-100B-GatedDeltaNet-pure; C=$HMT_WORK/ckpt/gdn_hmt_v22; O=$HMT_WORK/results/ruler/_dbg_gdn_short
declare -A V=(
  [base]="{\"ckpt\": \"$HMT_WORK/ckpt/gdn_base_ft\", \"mode\": \"base\"}"
  [v22]="{\"ckpt\": \"$C\", \"mode\": \"hmt\"}"
  [noreread]="{\"ckpt\": \"$C\", \"mode\": \"hmt\", \"hmt\": {\"episodic_topk\": 0}}"
  [before_query]="{\"ckpt\": \"$C\", \"mode\": \"hmt\", \"hmt\": {\"episodic_place\": \"before_query\"}}"
  [seg4k]="{\"ckpt\": \"$C\", \"mode\": \"hmt\", \"hmt\": {\"segment_len\": 4096}}"
)
for k in base v22 noreread before_query seg4k; do
  mkdir -p $O/$k
  python -m hmt2.eval_ruler run --spec "${V[$k]}" --out $O/$k --rank 0 --world 1 --tokenizer $TOK --lengths 4096 8192 \
    --limit 25 > $O/$k/rank0.log 2>&1
  python -m hmt2.eval_ruler score --out $O/$k --tokenizer $TOK --lengths 4096 8192 --limit 25 2>&1 | tail -4 | sed "s/^/$k /"
done
