#!/bin/bash
#SBATCH --gpus=mi210:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:30:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -c "import torch; f,t=torch.cuda.mem_get_info(); print(f'free {f/2**30:.1f}/{t/2**30:.1f} GiB')"
GD=$HMT_WORK/data/train/m-a-p__1.3B-100B-GatedDeltaNet-pure_L16384
for R in "11500 12500" "15500 16384"; do
python -m hmt2.tests.test_mixer_ckpt_equiv --backbone $HMT_WORK/models/gka-1.3B-from-gdn-init --init_ckpt $HMT_WORK/ckpt/gka_prime \
  --data $GD --heads 5:12 --min_len ${R% *} --max_len ${R#* } 2>&1 | grep -E "RESULT|Error|error" | sed 's/^/GKA /'
done
python -m hmt2.tests.test_mixer_ckpt_equiv --backbone m-a-p/1.3B-100B-GatedDeltaNet-pure --init_ckpt $HMT_WORK/ckpt/gdn_base_ft \
  --data $GD --heads 5:6 2>&1 | grep -E "RESULT|Error|error" | sed 's/^/GDN /'
