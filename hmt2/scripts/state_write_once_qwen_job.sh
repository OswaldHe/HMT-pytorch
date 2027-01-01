#!/bin/bash
#SBATCH --gpus=mi210:1
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 01:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# Write-once A/B on the Qwen3.5 state path through train.py's batched entry point (model(samples=...) -> forward_batch)
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -c "import torch; f,t=torch.cuda.mem_get_info(); print(f'free {f/2**30:.1f}/{t/2**30:.1f} GiB')"
C=$HMT_WORK/ckpt/q08_hmt_v22_L2k
python -m hmt2.tests.test_state_write_once --backbone Qwen/Qwen3.5-0.8B-Base --init_ckpt $C --cfg_from $C/meta.json \
  --data $HMT_WORK/data/train/Qwen__Qwen3.5-0.8B-Base_L16384 --heads x --batch 2 --min_len 7000 --max_len 9000 \
  --seq W,R,W 2>&1 | grep -E "RESULT|top rel|^run |batched|Error|error" | sed 's/^/Q08 /'
