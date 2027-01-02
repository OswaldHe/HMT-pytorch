#!/bin/bash
# Usage: sbatch [slurm opts] hmt2/scripts/eval_job.sh <ruler|longbench> '<spec json>' <out_dir> [extra args...]
# Runs one shard per GPU (4 x MI210), then scores.
#SBATCH --gpus=mi210:4
#SBATCH -c 32
#SBATCH --mem=256G
#SBATCH -t 12:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh
cd $HMT_ROOT
# leaked VRAM on some MI210s (see wait_gpus.py): a 4B eval needs ~12 GiB per GPU; wait, then exit cleanly instead of OOMing
MIN_FREE_GIB=${MIN_FREE_GIB:-14} python hmt2/scripts/wait_gpus.py 600 || exit 3
BENCH=$1; SPEC=$2; OUT=$3; shift 3
mkdir -p $OUT
# number of shards = GPUs in the allocation unless NGPU is given (a default of 4 on a 2-GPU job crashed ranks 2-3)
NG=${NGPU:-${SLURM_GPUS_ON_NODE:-$(echo ${ROCR_VISIBLE_DEVICES:-0,1,2,3} | tr ',' '\n' | wc -l)}}
echo "host $(hostname) bench $BENCH out $OUT spec $SPEC" | tee -a $OUT/launch.log
if [[ "$SPEC" == prereg:* ]]; then SPECARGS=(--prereg "${SPEC#prereg:}"); else SPECARGS=(--spec "$SPEC"); fi
for r in $(seq 0 $((NG-1))); do
  HIP_VISIBLE_DEVICES=$r python -m hmt2.eval_$BENCH run "${SPECARGS[@]}" --out $OUT --rank $r --world $NG "$@" > $OUT/rank$r.log 2>&1 &
done
wait
for r in $(seq 0 $((NG-1))); do
  if ! grep -q "finished" $OUT/rank$r.log; then
    echo "shard $r did not finish (see $OUT/rank$r.log); refusing to score a partial evaluation" | tee -a $OUT/launch.log
    exit 1
  fi
done
python -m hmt2.eval_$BENCH score --out $OUT "$@" 2>&1 | tee $OUT/score.txt
