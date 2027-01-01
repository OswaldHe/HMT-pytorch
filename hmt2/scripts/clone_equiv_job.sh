#!/bin/bash
#SBATCH --gpus=mi210:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
GD=$HMT_WORK/data/train/m-a-p__1.3B-100B-GatedDeltaNet-pure_L16384
for flag in 1 0; do
  HMT_NO_STATE_CLONE=$flag python -m hmt2.tests.test_state_clone_equiv --backbone $HMT_WORK/models/gka-1.3B-from-gdn-init \
    --init_ckpt $HMT_WORK/ckpt/gka_prime --data $GD --heads 5:12 2>&1 | grep RESULT | sed 's/^/GKA /'
done
for flag in 1 0; do
  HMT_NO_STATE_CLONE=$flag python -m hmt2.tests.test_state_clone_equiv --backbone m-a-p/1.3B-100B-GatedDeltaNet-pure \
    --init_ckpt $HMT_WORK/ckpt/gdn_base_ft --data $GD --heads 5:6 2>&1 | grep RESULT | sed 's/^/GDN /'
done
