#!/bin/bash
# SSM experiments: baseline FT vs HMT-v2c (carried state + episodic recall + memory) on GDN / KDA / GKA.
# Usage: hmt2/scripts/ssm_runs.sh <gdn|kda|gka|gka_prime> [steps] [ngpu]
B=$1; STEPS=${2:-500}; NG=${3:-4}
W=/home/oswaldhe/hmt_work
cd /home/oswaldhe/HMT-pytorch
V2C="--hmt.segment_len 2048 --hmt.num_mem 8 --hmt.num_sensory 32 --hmt.mem_norm true --hmt.recall_norm true --hmt.query_full true --hmt.episodic_topk 16 --hmt.episodic_chunk 128 --hmt.episodic_heads 4 --hmt.episodic_tf 0.5 --hmt.episodic_loss 1.0 --hmt.carry_state true"
COMMON="--steps $STEPS --global_bs 16 --lr 2e-5 --hmt_lr 2e-4 --eval_every 125"
case $B in
  gdn) BB=m-a-p/1.3B-100B-GatedDeltaNet-pure; EXTRA="" ;;
  kda) BB=openeurollm/kda-sigmoid-1.3B-100B; EXTRA="" ;;
  gka) BB=$W/models/gka-1.3B-from-gdn-init; EXTRA="--init_ckpt $W/ckpt/gka_prime --data $W/data/train/m-a-p__1.3B-100B-GatedDeltaNet-pure_L16384" ;;
  gka_prime)
    NGPU=$NG sbatch --gpus=mi210:$NG -c $((8*NG)) --mem=$((64*NG))G -J gka_prime hmt2/scripts/train_job.sh \
      --backbone $W/models/gka-1.3B-from-gdn-init --mode base --run gka_prime --data $W/data/train/fineweb_gdn_tok_L4096 \
      --max_len 4096 --steps ${STEPS} --global_bs 64 --lr 1e-4 --warmup 50 --eval_every 200 --min_lr_ratio 0.1
    exit 0 ;;
esac
NGPU=$NG sbatch --gpus=mi210:$NG -c $((8*NG)) --mem=$((64*NG))G -J base_$B hmt2/scripts/train_job.sh --backbone $BB --mode base --run ${B}_base_ft $COMMON $EXTRA
NGPU=$NG sbatch --gpus=mi210:$NG -c $((8*NG)) --mem=$((64*NG))G -J hmt_$B hmt2/scripts/train_job.sh --backbone $BB --mode hmt --run ${B}_hmt_v2c_L2k $COMMON $EXTRA $V2C
