#!/bin/bash
#SBATCH --gpus=mi210:4
#SBATCH -c 16
#SBATCH --mem=150G
#SBATCH -t 24:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# Qwen3.5-4B HMT v2.4 (post-hoc, pre-registered: 4K segment, 8 re-read chunks; otherwise = v2.2); probe heads from the training-data rule (probe_heads_q4b.json)
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
# default allocator: expandable_segments + multi-process RCCL made GEMMs ~5x slower (EXPERIMENTS.md, 2027-01-02);
# runs before 2027-01-02 used expandable_segments:True (identical math, ~3x slower)
unset PYTORCH_CUDA_ALLOC_CONF
HEADS=$(python -c "import json; print(json.load(open('$HMT_WORK/results/probe_heads_q4b.json'))['chosen_heads'])")
echo "probe heads: $HEADS"
python hmt2/scripts/wait_gpus.py ${WAIT_GPUS_S:-900} || exit 1
torchrun --nproc_per_node ${NGPU:-4} --master_port $((29500 + RANDOM % 1000)) -m hmt2.train \
  --backbone Qwen/Qwen3.5-4B-Base --data $HMT_WORK/data/train/Qwen__Qwen3.5-0.8B-Base_L16384 --mode hmt --run q4b_hmt_v24 \
  --lora_r 16 --lora_alpha 32 --steps 250 --global_bs 16 --lr 1e-4 --hmt_lr 2e-4 --eval_every 125 --summary_mb 4 \
  --hmt.segment_len 4096 --hmt.num_mem 8 --hmt.num_sensory 32 --hmt.mem_norm true --hmt.recall_norm true \
  --hmt.query_full true --hmt.episodic_topk 8 --hmt.episodic_chunk 128 --hmt.episodic_tf 0.5 --hmt.episodic_loss 0.0 \
  --hmt.carry_state true --hmt.carry_clean true --hmt.episodic_neighbors 1 --hmt.episodic_merge true \
  --hmt.episodic_attn 8 --hmt.episodic_attn_int8 true --hmt.episodic_attn_heads "$HEADS"
