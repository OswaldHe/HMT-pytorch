#!/bin/bash
#SBATCH --gpus=mi210:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 1:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# episodic_budget checks: previous-commit prefill dump (worktree HEAD) vs this tree, analytic state bound
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
MIN_FREE_GIB=${MIN_FREE_GIB:-20} python hmt2/scripts/wait_gpus.py 600 || exit 3
HEADTREE=${HEADTREE:?}
REF=$HMT_WORK/logs/test_budget_ref.pt
(cd $HEADTREE && PYTHONPATH=$HEADTREE python $HMT_ROOT/hmt2/tests/test_budget.py dump $REF) 2>&1 | grep -vE "Warning|warn\("
PYTHONPATH=$HMT_ROOT python hmt2/tests/test_budget.py check $REF 2>&1 | grep -vE "Warning|warn\("
