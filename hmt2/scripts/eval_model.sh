#!/bin/bash
# Submit RULER + LongBench evaluations for one model spec.
# Usage: hmt2/scripts/eval_model.sh <name> '<spec json>' [ngpu] [ruler extra args]
NAME=$1; SPEC=$2; NG=${3:-4}; shift 3; EXTRA="$@"
R=/home/oswaldhe/hmt_work/results
cd /home/oswaldhe/HMT-pytorch
NGPU=$NG sbatch --gpus=mi210:$NG -c $((8*NG)) --mem=$((64*NG))G -J r_$NAME hmt2/scripts/eval_job.sh ruler "$SPEC" $R/ruler/$NAME $EXTRA
NGPU=$NG sbatch --gpus=mi210:$NG -c $((8*NG)) --mem=$((64*NG))G -J lb_$NAME hmt2/scripts/eval_job.sh longbench "$SPEC" $R/longbench/$NAME
