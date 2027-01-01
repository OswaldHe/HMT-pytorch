#!/bin/bash
#SBATCH --gpus=mi210:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# HMT training-memory profile (GKA primed model, v2.2 config), one sample at ~8K and one at ~12K tokens
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -c "import torch; f,t=torch.cuda.mem_get_info(); print(f'free {f/2**30:.1f}/{t/2**30:.1f} GiB')"
for R in "11500 12500"; do for X in "" "--del_out"; do
python -m hmt2.tests.profile_hmt_mem --backbone $HMT_WORK/models/gka-1.3B-from-gdn-init --init_ckpt $HMT_WORK/ckpt/gka_prime \
  --data $HMT_WORK/data/train/m-a-p__1.3B-100B-GatedDeltaNet-pure_L16384 --heads 5:12 --min_len ${R% *} --max_len ${R#* } $X 2>&1 \
  | grep -vE "Warning|warn\(|deprecated"
done; done
