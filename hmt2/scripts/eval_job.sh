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
BENCH=$1; SPEC=$2; OUT=$3; shift 3
mkdir -p $OUT
NG=${NGPU:-4}
echo "host $(hostname) bench $BENCH out $OUT spec $SPEC" | tee -a $OUT/launch.log
if [[ "$SPEC" == prereg:* ]]; then SPECARGS=(--prereg "${SPEC#prereg:}"); else SPECARGS=(--spec "$SPEC"); fi
for r in $(seq 0 $((NG-1))); do
  HIP_VISIBLE_DEVICES=$r python -m hmt2.eval_$BENCH run "${SPECARGS[@]}" --out $OUT --rank $r --world $NG "$@" > $OUT/rank$r.log 2>&1 &
done
wait
python -m hmt2.eval_$BENCH score --out $OUT "$@" 2>&1 | tee $OUT/score.txt
