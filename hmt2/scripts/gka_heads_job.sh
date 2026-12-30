#!/bin/bash
#SBATCH --gpus=mi210:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# Probe-head selection for the primed GKA model by the pre-registered rule (training-distribution synthetic val only)
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
python -m hmt2.analyze_heads --ckpt $HMT_WORK/ckpt/gka_prime --layers 24 --sets synth_16k synth_32k \
  --val $HMT_WORK/data/train/m-a-p__1.3B-100B-GatedDeltaNet-pure_L16384/val.pkl \
  --hmt '{"carry_state": true, "carry_clean": true, "num_mem": 8, "mem_norm": true, "recall_norm": true, "query_full": true, "episodic_neighbors": 1, "episodic_merge": true}' \
  --out $HMT_WORK/results/probe_heads_gka.json
