#!/bin/bash
#SBATCH --gpus=mi210:2
#SBATCH -c 16
#SBATCH --mem=120G
#SBATCH -t 01:30:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# Why is each GPU ~3.4x slower when two training processes run on a node? (timing only; 2 steps, step-2 timers)
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
MIN_FREE_GIB=${MIN_FREE_GIB:-31} python hmt2/scripts/wait_gpus.py 600 || exit 3
HEADS=$(python -c "import json; print(json.load(open('$HMT_WORK/results/probe_heads_q4b.json'))['chosen_heads'])")
COMMON="--backbone Qwen/Qwen3.5-4B-Base --data $HMT_WORK/data/train/Qwen__Qwen3.5-0.8B-Base_L16384 --lora_r 16 --lora_alpha 32
  --steps 2 --lr 1e-4 --hmt_lr 2e-4 --eval_every 1000 --log_every 1 --val_limit 1 --summary_mb 4 --profile_step 2
  --mode hmt --hmt.segment_len 2048 --hmt.num_mem 8 --hmt.num_sensory 32 --hmt.mem_norm true --hmt.recall_norm true
  --hmt.query_full true --hmt.episodic_topk 24 --hmt.episodic_chunk 128 --hmt.episodic_tf 0.5 --hmt.episodic_loss 0.0
  --hmt.carry_state true --hmt.carry_clean true --hmt.episodic_neighbors 1 --hmt.episodic_merge true
  --hmt.episodic_attn 8 --hmt.episodic_attn_int8 true --hmt.episodic_attn_heads $HEADS"
show() { grep -E "^PROFILE|^step=2" $HMT_WORK/logs/diag_$1.log | cut -c1-260; rm -rf $HMT_WORK/ckpt/diag_$1*; }
port() { echo $((29500 + RANDOM % 1000)); }
echo "nproc $(nproc) cpus $(grep Cpus_allowed_list /proc/self/status)"
# sample clocks / power of the allocated GPUs every 15 s (is the slowdown core-clock throttling?)
( while true; do echo "SMI $(date +%T) $(rocm-smi --showpower --showclocks --showtemp 2>/dev/null | grep -E 'sclk|Power \(|Temperature \(Sensor junction' | tr -s ' ' | tr '\n' '|')"; sleep 15; done ) &
SMI=$!
echo "=== idle"; sleep 1
# A: two independent single-process runs at the same time (no DDP, no communication)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ " ${DIAG:-A B C D} " == *" A "* ]]; then
HIP_VISIBLE_DEVICES=0 torchrun --nproc_per_node 1 --master_port $(port) -m hmt2.train $COMMON --global_bs 2 --run diag_A0 > $HMT_WORK/logs/diag_A0.log 2>&1 &
PA=$!
HIP_VISIBLE_DEVICES=1 torchrun --nproc_per_node 1 --master_port $(port) -m hmt2.train $COMMON --global_bs 2 --run diag_A1 > $HMT_WORK/logs/diag_A1.log 2>&1 &
PB=$!
wait $PA $PB; echo "=== A (2 independent procs)"; show A0; show A1  # (not a bare wait: the SMI loop never ends)
fi
# B: DDP, default caching allocator (no expandable segments)
PYTORCH_CUDA_ALLOC_CONF= torchrun --nproc_per_node 2 --master_port $(port) -m hmt2.train $COMMON --global_bs 4 --run diag_B > $HMT_WORK/logs/diag_B.log 2>&1
echo "=== B (DDP, expandable_segments off)"; show B
# C: DDP, 8 OMP threads per rank (torchrun sets 1)
OMP_NUM_THREADS=8 torchrun --nproc_per_node 2 --master_port $(port) -m hmt2.train $COMMON --global_bs 4 --run diag_C > $HMT_WORK/logs/diag_C.log 2>&1
echo "=== C (DDP, OMP 8)"; show C
# D: a single process alone on the node's allocation (reference under the same conditions)
HIP_VISIBLE_DEVICES=0 torchrun --nproc_per_node 1 --master_port $(port) -m hmt2.train $COMMON --global_bs 2 --run diag_D > $HMT_WORK/logs/diag_D.log 2>&1
echo "=== D (1 proc alone)"; show D
kill $SMI
