#!/bin/bash
# enqueue.sh QNAME NAME BENCH SPEC_JSON OUT WORLD [extra eval args...]
#   adds WORLD one-GPU shard items for `python -m hmt2.eval_<BENCH> run` to the pool queue (score later, on CPU:
#   python -m hmt2.eval_<BENCH> score --out OUT [extra args])
QN=$1; NAME=$2; BENCH=$3; SPEC=$4; OUT=$5; W=$6; shift 6
Q=/home/oswaldhe/hmt_work/queue/$QN/todo; mkdir -p $Q $OUT
EXTRA=$(printf " %q" "$@")
for r in $(seq 0 $((W-1))); do
  f=$Q/$(date +%s%N)_${NAME}_r$r.sh
  cat > $f.tmp <<ITEM
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd \$HMT_ROOT
MIN_FREE_GIB=\${MIN_FREE_GIB:-14} python hmt2/scripts/wait_gpus.py 600 || exit 3
echo "host \$(hostname) bench $BENCH out $OUT spec $(printf %q "$SPEC") rank $r/$W" >> $OUT/launch.log
python -m hmt2.eval_$BENCH run --spec $(printf %q "$SPEC") --out $OUT --rank $r --world $W$EXTRA > $OUT/rank$r.log 2>&1
grep -q finished $OUT/rank$r.log
ITEM
  mv $f.tmp $f
done
echo "queued $W item(s) for $NAME"
