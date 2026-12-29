# Experiment log (HMT v2)

Raw logs: `$HMT_WORK/logs/<run>/{metrics.jsonl,args.json,tb/}`, slurm stdout in `$HMT_WORK/logs/slurm/`,
eval outputs in `$HMT_WORK/results/{ruler,longbench}/<run>/` (`HMT_WORK=/home/oswaldhe/hmt_work`).

## Setup (2026-12-29)
* Hardware: 4x MI210 (64 GB) per job, ROCm 7.1, torch 2.13.0+rocm7.1, transformers 5.27, fla 0.6.2 (uv venv `.venv`).
* Backbones
  * **Qwen3.5-0.8B-Base** (Mar 2026; hybrid 18 Gated-DeltaNet + 6 gated-attention layers, 262K native context)
  * **GDN-1.3B** `m-a-p/1.3B-100B-GatedDeltaNet-pure` (fla, 100B tokens, 2K ctx)
  * **KDA-1.3B** `openeurollm/kda-sigmoid-1.3B-100B` (Kimi Delta Attention, 100B tokens, 4K ctx; routed to upstream fla `chunk_kda`)
  * **GKA-1.3B** primed from GDN-1.3B (no small GKA checkpoint exists; `hmt2/prime_gka.py`)
* Training mixture (per tokenizer, identical for every run): 12,000 samples / 145M tokens, mean 12.1K tokens, max 16K:
  40% LongAlign-10k (EN), 35% synthetic KV retrieval over PG19 (templates unlike RULER), 25% PG19 LM windows.
* Fine-tuning: 500 steps x 16 samples (~97M tokens), AdamW (0.9, 0.95), lr 2e-5 backbone / 2e-4 HMT params, 30 warmup,
  cosine to 10%, clip 1.0, bf16 autocast, full fine-tuning, gradient checkpointing.

## Throughput notes
* Qwen3.5-0.8B baseline 16K sample fwd+bwd 2.55 s/GPU (profile: GEMM 35%, flash-attn hd256 23%, GDN 12%, CE 12%).
* HMT (L=2048, 8 segments) 3.55 s/GPU per 16K sample; compute-bound (segment-synchronous batching gives no gain);
  no-checkpointing OOMs at 16K. Training: baseline ~15 s/step, HMT ~27 s/step on 2 GPUs (global bs 16).
* Eval: decode ~40 ms/step regardless of batch size (launch-bound) -> per-sample prefill + merged-cache batched decode.

## Runs
| run | model | status | notes |
|---|---|---|---|
| q08_base_ft | Qwen3.5-0.8B, full-context FT | running | synth loss ~0.01 within 50 steps (full attention solves KV retrieval) |
| q08_hmt_faithful_L2k | HMT paper config (L=2048, 1 mem, 32 sensory, N=400, 50-step stage 1) | running | val@125: synth exact 23/12.5/4% (8/16/32K) ~= what a 2K window sees; pg19 3.03 vs 2.91 base; longalign 1.58 vs 1.27; soft-recall CE ~27 (saturated softmax) |

## Observations / decisions
1. Faithful HMT recall query = summary of the *first half* of the final segment, which for QA/NIAH is haystack, not
   the question -> recall cannot be query-driven; one 1024-d memory per 2K segment cannot store exact needles.
   -> v2: query from the full final segment + token-level episodic recall of raw chunks (+ supervised retrieval loss).
2. Baseline FT val@125: synth exact 100/100/98% at 8/16/32K (32K = 2x training length), pg19 2.91, longalign 1.27:
   the full-context hybrid is near-perfect at retrieval up to 32K -> HMT can only win at matched window (paper
   protocol), at lengths where full attention degrades, or on pure-SSM backbones.
3. Faithful HMT's soft recall logits (raw dot products of final-layer states / sqrt(d)) saturate -> v2 `recall_norm`.
4. Episodic scores need cosine normalisation (raw dot products of final-layer states gave init loss 12.7 vs log(#chunks)=5).
