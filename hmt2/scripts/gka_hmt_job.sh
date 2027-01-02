#!/bin/bash
#SBATCH --gpus=mi210:2
#SBATCH -c 16
#SBATCH --mem=150G
#SBATCH -t 24:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# HMT v2.2 (pre-registered) on the primed GKA model; probe heads read from the rule-based selection (gka_heads_job.sh)
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
# default allocator: expandable_segments + multi-process RCCL made GEMMs ~5x slower (EXPERIMENTS.md, 2027-01-02);
# runs before 2027-01-02 used expandable_segments:True (identical math, ~3x slower)
unset PYTORCH_CUDA_ALLOC_CONF
HEADS=$(python -c "import json; print(json.load(open('$HMT_WORK/results/probe_heads_gka.json'))['chosen_heads'])")
echo "GKA probe heads: $HEADS"
python hmt2/scripts/wait_gpus.py ${WAIT_GPUS_S:-900} || exit 1
torchrun --nproc_per_node ${NGPU:-2} --master_port $((29500 + RANDOM % 1000)) -m hmt2.train \
  --backbone $HMT_WORK/models/gka-1.3B-from-gdn-init --init_ckpt $HMT_WORK/ckpt/gka_prime \
  --data $HMT_WORK/data/train/m-a-p__1.3B-100B-GatedDeltaNet-pure_L16384 --mode hmt --run gka_hmt_v22 \
  --steps 300 --global_bs 16 --lr 2e-5 --hmt_lr 2e-4 --eval_every 100 \
  --hmt.segment_len 2048 --hmt.num_mem 8 --hmt.num_sensory 32 --hmt.mem_norm true --hmt.recall_norm true \
  --hmt.query_full true --hmt.episodic_topk 24 --hmt.episodic_chunk 128 --hmt.episodic_tf 0.5 --hmt.episodic_loss 0.0 \
  --hmt.carry_state true --hmt.carry_clean true --hmt.episodic_neighbors 1 --hmt.episodic_merge true \
  --hmt.episodic_attn 24 --hmt.episodic_attn_int8 true --hmt.episodic_attn_heads "$HEADS" "$@"
