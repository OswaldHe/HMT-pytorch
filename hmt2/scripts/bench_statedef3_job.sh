#!/bin/bash
#SBATCH --gpus=mi210:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -p batch
#SBATCH -o /home/oswaldhe/hmt_work/logs/slurm/%x-%j.out
# State definition v3 (2027-01-02): the probe's query-pass capture buffers (pinned by 64-token views until the next
# call, 33.6 MB at 4B) are freed right after chunk selection -- outputs identical. Every arm is re-measured with the
# same code; the v2-definition files are kept as *_statedef2.json.
source /home/oswaldhe/HMT-pytorch/hmt2/env.sh; cd $HMT_ROOT
MIN_FREE_GIB=${MIN_FREE_GIB:-24} python hmt2/scripts/wait_gpus.py 600 || exit 3
E=$HMT_WORK/results/efficiency; C=$HMT_WORK/ckpt
for t in q4b qwen08 gdn; do [ -f $E/$t.json ] && [ ! -f $E/${t}_statedef2.json ] && mv $E/$t.json $E/${t}_statedef2.json; done
B="python -m hmt2.bench_efficiency"
$B --out $E/q4b.json --lengths 8192 16384 32768 65536 131072 \
  --spec "swa6k={\"ckpt\": \"$C/q4b_swa6k_ft\", \"mode\": \"base\"}" \
  --spec "hmt_v22={\"ckpt\": \"$C/q4b_hmt_v22\", \"mode\": \"hmt\"}" \
  --spec "hmt_v22_L4k_t8={\"ckpt\": \"$C/q4b_hmt_v22\", \"mode\": \"hmt\", \"hmt\": {\"segment_len\": 4096, \"episodic_topk\": 8}}" \
  --spec "swa8k={\"ckpt\": \"$C/q4b_swa8k_ft\", \"mode\": \"base\"}" \
  --spec "hmt_v24={\"ckpt\": \"$C/q4b_hmt_v24\", \"mode\": \"hmt\"}" \
  --spec "full_attention={\"ckpt\": \"$C/q4b_base_ft\", \"mode\": \"base\"}" 2>&1 | grep -vE "Warning|warn\("
$B --out $E/gdn.json \
  --spec "gdn={\"ckpt\": \"$C/gdn_base_ft\", \"mode\": \"base\"}" \
  --spec "gdn_hmt_v22={\"ckpt\": \"$C/gdn_hmt_v22\", \"mode\": \"hmt\"}" 2>&1 | grep -vE "Warning|warn\("
$B --out $E/qwen08.json --lengths 8192 16384 32768 65536 131072 262144 \
  --spec "full_attention={\"ckpt\": \"$C/q08_base_ft\", \"mode\": \"base\"}" \
  --spec "swa2k={\"ckpt\": \"$C/q08_swa2k_ft\", \"mode\": \"base\"}" \
  --spec "swa8k={\"ckpt\": \"$C/q08_swa8k_ft\", \"mode\": \"base\"}" \
  --spec "swa16k={\"ckpt\": \"$C/q08_base_ft\", \"mode\": \"base\", \"swa_window\": 16384}" \
  --spec "hmt_faithful={\"ckpt\": \"$C/q08_hmt_faithful_L2k\", \"mode\": \"hmt\"}" \
  --spec "hmt_v22={\"ckpt\": \"$C/q08_hmt_v22_L2k\", \"mode\": \"hmt\"}" \
  --spec "hmt_v22_lite={\"ckpt\": \"$C/q08_hmt_v22_L2k\", \"mode\": \"hmt\", \"hmt\": {\"episodic_attn_heads\": \"3:1,5:1\", \"episodic_topk\": 12}}" 2>&1 | grep -vE "Warning|warn\("
