#!/bin/bash
# Usage: sbatch [opts] hmt2/scripts/train_job.sh <train.py args...>
#SBATCH --gpus=mi210:4
#SBATCH -c 32
#SBATCH --mem=256G
#SBATCH -t 24:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh
cd $HMT_ROOT
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
NG=${NGPU:-${SLURM_GPUS_ON_NODE:-$(echo ${ROCR_VISIBLE_DEVICES:-0,1,2,3} | tr ',' '\n' | wc -l)}}  # GPUs in the allocation
python hmt2/scripts/wait_gpus.py ${WAIT_GPUS_S:-900} || exit 1
PORT=$((29500 + RANDOM % 1000))
echo "host $(hostname) args $@"
torchrun --nproc_per_node $NG --master_port $PORT -m hmt2.train "$@"
