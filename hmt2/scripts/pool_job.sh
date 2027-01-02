#!/bin/bash
#SBATCH --gpus=mi210:4
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 14:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# One 4-GPU allocation used as a pool (leaked VRAM differs per GPU, and the QoS caps us at 4 GPUs):
#   * TRAIN_LIST (space-separated scripts) run one after another on the NTRAIN GPUs with the most free memory;
#   * every other GPU runs a worker that executes queue items ($HMT_WORK/queue/<name>/todo/*.sh, oldest first),
#     each with ROCR_VISIBLE_DEVICES=<its GPU>; items may be added while the job runs (scripts/enqueue.sh);
#   * when the training list is done its GPUs become workers too; workers exit once training is done and the
#     queue is empty.
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
Q=$HMT_WORK/queue/${QNAME:?}; mkdir -p $Q/todo $Q/running $Q/done $Q/failed; rm -f $Q/train_done
NTRAIN=${NTRAIN:-2}
read -r TRAIN_GPUS POOL_GPUS < <(python - <<PY
import torch
n = torch.cuda.device_count(); f = [(torch.cuda.mem_get_info(i)[0] / 2**30, i) for i in range(n)]
print("free GiB:", ", ".join(f"gpu{i} {g:.1f}" for g, i in f), file=__import__("sys").stderr)
t = sorted(i for _, i in sorted(f, reverse=True)[:$NTRAIN] if "${TRAIN_LIST}")
print(",".join(map(str, t)) or "-", " ".join(str(i) for i in range(n) if i not in t))
PY
)
echo "host $(hostname) train GPUs $TRAIN_GPUS pool GPUs $POOL_GPUS queue $Q"
worker() {
  local g=$1
  while true; do
    f=$(ls $Q/todo/*.sh 2>/dev/null | head -1)
    if [ -z "$f" ]; then
      [ -e $Q/train_done ] && break
      sleep 30; continue
    fi
    b=$(basename $f)
    mv $f $Q/running/$b 2>/dev/null || continue
    echo "$(date +%T) gpu$g start $b"
    if ROCR_VISIBLE_DEVICES=$g bash $Q/running/$b > $Q/running/$b.log 2>&1; then d=done; else d=failed; fi
    mv $Q/running/$b $Q/running/$b.log $Q/$d/
    echo "$(date +%T) gpu$g $d $b"
  done
}
if [ "$TRAIN_GPUS" != "-" ]; then
  (
    for t in $TRAIN_LIST; do
      echo "$(date +%T) train start $t on $TRAIN_GPUS"
      ROCR_VISIBLE_DEVICES=$TRAIN_GPUS NGPU=$NTRAIN bash $t > $Q/train_$(basename $t).log 2>&1
      echo "$(date +%T) train exit $? $t"
    done
    touch $Q/train_done
    for g in ${TRAIN_GPUS//,/ }; do worker $g & done
    wait
  ) &
else
  touch $Q/train_done
fi
for g in $POOL_GPUS; do worker $g & done
wait
echo "$(date +%T) pool done"
