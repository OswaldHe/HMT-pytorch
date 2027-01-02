#!/bin/bash
#SBATCH --gpus=mi210:4
#SBATCH -c 32
#SBATCH --mem=150G
#SBATCH -t 12:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# Round 2 "fast recipe" for Qwen3.5-4B HMT v2.2: identical model / data order / hyper-parameters except
#   * --hmt.summary_grad false  (representation-extraction pass without autograd; -19% step time on one GPU)
#   * --steps 125               (half the samples: v2.2's validation was flat between step 125 and 250)
#   * allocator setting for multi-process DDP (ALLOC env; see EXPERIMENTS.md "multi-process slowdown")
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
export PYTORCH_CUDA_ALLOC_CONF=${ALLOC-}  # default allocator (expandable_segments slows multi-process DDP ~3x)
NG=${NGPU:-4}
if [ -n "$PICK" ]; then  # leaked VRAM differs per GPU: train on the NG allocated GPUs with the most free memory
  export CUDA_VISIBLE_DEVICES=$(python -c "
import torch; n=torch.cuda.device_count(); f=sorted(((torch.cuda.mem_get_info(i)[0], i) for i in range(n)), reverse=True)
print(','.join(str(i) for _, i in sorted(f[:$NG], key=lambda t: t[1])))")
  echo "picked CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
fi
MIN_FREE_GIB=${MIN_FREE_GIB:-31} python hmt2/scripts/wait_gpus.py 900 || exit 3
HEADS=$(python -c "import json; print(json.load(open('$HMT_WORK/results/probe_heads_q4b.json'))['chosen_heads'])")
torchrun --nproc_per_node $NG --master_port $((29500 + RANDOM % 1000)) -m hmt2.train \
  --backbone Qwen/Qwen3.5-4B-Base --data $HMT_WORK/data/train/Qwen__Qwen3.5-0.8B-Base_L16384 --mode hmt --run ${RUN:-q4b_hmt_fast} \
  --lora_r 16 --lora_alpha 32 --steps ${STEPS:-125} --global_bs 16 --lr 1e-4 --hmt_lr 2e-4 --eval_every ${STEPS:-125} --summary_mb 4 \
  --warmup 30 --hmt.summary_grad false \
  --hmt.segment_len 2048 --hmt.num_mem 8 --hmt.num_sensory 32 --hmt.mem_norm true --hmt.recall_norm true \
  --hmt.query_full true --hmt.episodic_topk 24 --hmt.episodic_chunk 128 --hmt.episodic_tf 0.5 --hmt.episodic_loss 0.0 \
  --hmt.carry_state true --hmt.carry_clean true --hmt.episodic_neighbors 1 --hmt.episodic_merge true \
  --hmt.episodic_attn 8 --hmt.episodic_attn_int8 true --hmt.episodic_attn_heads "$HEADS" ${EXTRA_ARGS}
