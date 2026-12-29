# Source this before running anything in hmt2 (works on login + compute nodes; all caches on shared NFS).
export HMT_ROOT=/home/oswaldhe/HMT-pytorch
export HMT_WORK=/home/oswaldhe/hmt_work
export HF_HOME=$HMT_WORK/hf_cache
export XDG_CACHE_HOME=$HMT_WORK/cache
export TRITON_CACHE_DIR=$HMT_WORK/cache/triton
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$HMT_ROOT:$PYTHONPATH
export HF_HUB_DISABLE_PROGRESS_BARS=1
source $HMT_ROOT/.venv/bin/activate
