#!/bin/bash
#SBATCH --gpus=mi210:2
#SBATCH -c 16
#SBATCH --mem=150G
#SBATCH -t 04:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# 4B training-throughput attribution: a few real train.py steps per configuration on the same seeded samples
# (timing only; throwaway runs tput_*, checkpoints deleted afterwards).
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
# default allocator: expandable_segments + multi-process RCCL made GEMMs ~5x slower (EXPERIMENTS.md, 2027-01-02);
# runs before 2027-01-02 used expandable_segments:True (identical math, ~3x slower)
unset PYTORCH_CUDA_ALLOC_CONF
HEADS=$(python -c "import json; print(json.load(open('$HMT_WORK/results/probe_heads_q4b.json'))['chosen_heads'])")
COMMON="--backbone Qwen/Qwen3.5-4B-Base --data $HMT_WORK/data/train/Qwen__Qwen3.5-0.8B-Base_L16384 --lora_r 16 --lora_alpha 32
  --steps ${TPUT_STEPS:-5} --global_bs 8 --lr 1e-4 --hmt_lr 2e-4 --eval_every 1000 --log_every 1 --val_limit 1 --summary_mb 4"
HMT="--mode hmt --hmt.segment_len 2048 --hmt.num_mem 8 --hmt.num_sensory 32 --hmt.mem_norm true --hmt.recall_norm true
  --hmt.query_full true --hmt.episodic_topk 24 --hmt.episodic_chunk 128 --hmt.episodic_tf 0.5 --hmt.episodic_loss 0.0
  --hmt.carry_state true --hmt.carry_clean true --hmt.episodic_neighbors 1 --hmt.episodic_merge true
  --hmt.episodic_attn 8 --hmt.episodic_attn_int8 true"
run() { name=$1; shift
  torchrun --nproc_per_node 2 --master_port $((29500 + RANDOM % 1000)) -m hmt2.train $COMMON --run tput_$name "$@" \
    2>&1 | grep -E "^step=|Error|error" | tail -8
  python - <<PY
import json
L=[json.loads(l) for l in open("$HMT_WORK/logs/tput_$name/metrics.jsonl") if '"sec_per_step"' in l]
L=[r for r in L if r["step"]>1]
print("TPUT $name", "sec/step %.1f" % (sum(r["sec_per_step"] for r in L)/len(L)), "tok/s %.0f" % (sum(r["tok_per_s"] for r in L)/len(L)),
      "mem %.1f" % max(r["mem_gb"] for r in L), "steps", [r["step"] for r in L], flush=True)
PY
  rm -rf $HMT_WORK/ckpt/tput_$name
}
for c in ${TPUT_CONFIGS:-v22 norecall noep nocarry mbs2 swa6k}; do
  case $c in
    v22) run v22 $HMT --hmt.episodic_attn_heads "$HEADS";;
    norecall) run norecall $HMT --hmt.episodic_attn_heads "$HEADS" --hmt.recall false;;
    noep) run noep $HMT --hmt.episodic_topk 0;;
    nocarry) run nocarry $HMT --hmt.episodic_attn_heads "$HEADS" --hmt.carry_state false --hmt.carry_clean false;;
    mbs2) run mbs2 $HMT --hmt.episodic_attn_heads "$HEADS" --micro_bs 2 --micro_tokens 65536;;
    swa6k) run swa6k --mode base --swa_window 6144;;
  esac
done
