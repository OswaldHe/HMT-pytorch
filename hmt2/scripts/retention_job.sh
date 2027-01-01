#!/bin/bash
#SBATCH --gpus=mi210:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
for m in $HMT_WORK/models/gka-1.3B-from-gdn-init m-a-p/1.3B-100B-GatedDeltaNet-pure; do
  echo "== $m"; python -m hmt2.tests.test_block_retention $m 2600 2>&1 | grep -vE "Warning|warn\(|deprecated"
done
