#!/bin/bash
#SBATCH --gpus=mi210:1
#SBATCH -c 8
#SBATCH --mem=80G
#SBATCH -t 02:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# 4B training-step profile (timing only; throwaway runs prof_*): phase timers at step 2, kernel table at step 3.
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MIN_FREE_GIB=${MIN_FREE_GIB:-55} python hmt2/scripts/wait_gpus.py || exit 1
HEADS=$(python -c "import json; print(json.load(open('$HMT_WORK/results/probe_heads_q4b.json'))['chosen_heads'])")
COMMON="--backbone Qwen/Qwen3.5-4B-Base --data $HMT_WORK/data/train/Qwen__Qwen3.5-0.8B-Base_L16384 --lora_r 16 --lora_alpha 32
  --steps 3 --global_bs ${GBS:-2} --lr 1e-4 --hmt_lr 2e-4 --eval_every 1000 --log_every 1 --val_limit 1 --summary_mb 4 --profile_step 2"
HMT="--mode hmt --hmt.segment_len 2048 --hmt.num_mem 8 --hmt.num_sensory 32 --hmt.mem_norm true --hmt.recall_norm true
  --hmt.query_full true --hmt.episodic_topk 24 --hmt.episodic_chunk 128 --hmt.episodic_tf 0.5 --hmt.episodic_loss 0.0
  --hmt.carry_state true --hmt.carry_clean true --hmt.episodic_neighbors 1 --hmt.episodic_merge true
  --hmt.episodic_attn 8 --hmt.episodic_attn_int8 true --hmt.episodic_attn_heads $HEADS"
run() { name=$1; shift
  echo "=== $name"
  torchrun --nproc_per_node ${NPROC:-1} --master_port $((29500 + RANDOM % 1000)) -m hmt2.train $COMMON --run prof_$name${TAG} "$@" \
    > $HMT_WORK/logs/prof_$name${TAG}.log 2>&1
  grep -E "^step=|^PROFILE|OutOfMemory" $HMT_WORK/logs/prof_$name${TAG}.log | cut -c1-600
  grep -A 52 "^KPROFILE self" $HMT_WORK/logs/prof_$name${TAG}.log | cut -c1-220
  rm -rf $HMT_WORK/ckpt/prof_$name${TAG}
}
[ -n "$RUN_TEST" ] && python hmt2/tests/test_summary_grad.py 2>&1 | grep -vE "Warning|warn\(" | tail -5
for c in ${PROF_CONFIGS:-v22 swa6k v22_nogc}; do
  case $c in
    v22) run v22 $HMT;;
    v22b) run v22b $HMT;;
    v22_nosg) run v22_nosg $HMT --hmt.summary_grad false;;
    v22_nogc) run v22_nogc $HMT --no_gc;;
    swa6k) run swa6k --mode base --swa_window 6144;;
  esac
done
