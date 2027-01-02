#!/bin/bash
# train_then_eval.sh RUN QNAME [extra train args...]: fast-recipe 4B HMT training (q4b_hmt_fast_job.sh) on the GPUs in
# ROCR_VISIBLE_DEVICES, then queue the tuning-split evaluations of the new checkpoint in pool queue QNAME.
RUN=$1; QN=$2; shift 2
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
RUN=$RUN EXTRA_ARGS="$*" bash hmt2/scripts/q4b_hmt_fast_job.sh || exit 1
C=$HMT_WORK/ckpt/$RUN; R=$HMT_WORK/results; E=hmt2/scripts/enqueue.sh
[ -d $C ] || { echo "no checkpoint $C"; exit 1; }
bash $E $QN lbd_$RUN longbench "{\"ckpt\": \"$C\", \"mode\": \"hmt\"}" $R/longbench_e_dev/$RUN 1 --split e_devsmall --dev
bash $E $QN lbd2_$RUN longbench "{\"ckpt\": \"$C\", \"mode\": \"hmt\"}" $R/longbench_e_dev2/$RUN 1 --split e_dev2 --dev
bash $E $QN rd_$RUN ruler "{\"ckpt\": \"$C\", \"mode\": \"hmt\"}" $R/ruler/$RUN 2 --limit 25 --lengths 4096 16384 65536 131072
