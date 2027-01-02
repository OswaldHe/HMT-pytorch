# HMT v2 vs baselines — status report

*Snapshot of 2027-01-02 (branch `v2-dev`). Covers the current headline model, **HMT v2.2**, and every baseline. Superseded HMT
variants that v2.2 already beats are omitted. Work in progress is listed in §8 and is not part of the results.*

---

## 1. Summary

| question | backbone | result (paired difference, 95% bootstrap CI) |
|---|---|---|
| RULER NIAH beyond the window, vs memory-matched SWA | Qwen3.5-4B | **+59.9 / +89.6 / +88.0** at 16K / 64K / 128K; tie at 4K (+0.1) |
| | Qwen3.5-0.8B (memory-capped v2.2-lite) | **+40.1 / +52.0 / +53.8 / +68.7** at 16K / 32K / 64K / 128K; loses at 8K (−7.4) |
| RULER NIAH, SSM + HMT vs the same SSM | Gated DeltaNet 1.3B | **+19.0 / +28.7 / +35.3 / +35.6** at 16K / 32K / 64K / 128K; loses at 4K (−2.9) |
| | Kimi Delta Attention 1.3B | **+15.1 / +25.6 / +27.4 / +24.1**; tie at 4K (+0.8) |
| | Gated KalmaNet 1.3B | **+8.6 / +9.1 / +17.4 / +22.6**; tie at 4K (+1.1) |
| LongBench, vs memory-matched SWA | Qwen3.5-4B | tie on all four held-out readings: +0.77, −1.04, −0.10, −2.47 (none significant); significant loss on 4–8K-word inputs (pooled −4.15) |
| | Qwen3.5-0.8B | LongBench v1 **+1.44 [+0.59, +2.31]**; LongBench-E tie (−0.23) |
| vs full attention (reference, not a target) | Qwen3.5-4B | RULER −0.8 / −0.6 / −1.9 / −6.0 (4K–128K); LongBench −5.5 (v1), −5.2 (e_test) |
| Memory at 128K | Qwen3.5-4B | HMT 0.23 GB vs SWA-6K 0.25 GB vs full attention 4.35 GB (19× less than full attention) |
| Latency at 128K (prefill + 32 tokens) | Qwen3.5-4B | HMT 24.6 s vs SWA-6K 19.2 s vs full attention 47.3 s (1.9× faster than full attention; 1.28× slower than SWA) |
| Latency at 256K | Qwen3.5-0.8B | HMT 15.2 s vs SWA-8K 13.9 s vs full attention 56.5 s (3.7× faster than full attention) |

**In one sentence:** HMT gives memory-bounded models the ability to retrieve from the whole context. At equal memory
it beats sliding-window attention by 40–90 points on RULER NIAH beyond the window, and it lifts three recurrent
architectures by 23–36 points at 128K. On natural long-context tasks (LongBench) it ties memory-matched SWA, with a
consistent weakness on 4–8K-word inputs.

---

## 2. Setup

### 2.1 Backbones

| backbone | Hugging Face checkpoint | architecture | pretraining context | fine-tuning |
|---|---|---|---|---|
| Qwen3.5-0.8B | [`Qwen/Qwen3.5-0.8B-Base`](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) | hybrid: 18 Gated-DeltaNet + 6 gated-attention layers | 262K | full |
| Qwen3.5-4B | [`Qwen/Qwen3.5-4B-Base`](https://huggingface.co/Qwen/Qwen3.5-4B-Base) | hybrid: 24 Gated-DeltaNet + 8 gated-attention layers (GQA, 4 KV heads × 256) | 262K | LoRA r = 16, α = 32 (30.5M trainable) |
| Gated DeltaNet (GDN) 1.3B | [`m-a-p/1.3B-100B-GatedDeltaNet-pure`](https://huggingface.co/m-a-p/1.3B-100B-GatedDeltaNet-pure) | pure recurrent (flash-linear-attention) | 2K, 100B tokens | full |
| Kimi Delta Attention (KDA) 1.3B | [`openeurollm/kda-sigmoid-1.3B-100B`](https://huggingface.co/openeurollm/kda-sigmoid-1.3B-100B) | pure recurrent; attention routed to fla `chunk_kda` | 4K, 100B tokens | full |
| Gated KalmaNet (GKA) 1.3B | none public: converted from the GDN-1.3B checkpoint and primed (`hmt2/prime_gka.py`) | pure recurrent (fla GKA kernels; heads split 8×256 → 16×128) | — | full |

### 2.2 HMT v2.2 (the evaluated method)

HMT processes the input in segments. For each segment it:
- summarises the segment into memory tokens;
- recalls past memories with a query from the current segment;
- carries the backbone's recurrent (linear-attention / SSM) state across segments.

For the final (query) segment it also re-reads raw chunks of earlier context, selected by the backbone's own
attention keys. v2.2 extends the original HMT with:

| component | setting |
|---|---|
| segment length / sensory tokens | 2,048 / 32 |
| memory | 8 memory tokens per segment, RMS-normalised; cosine recall over the 400 most recent memories with a learned temperature |
| recall query | the final segment's query is summarised from the whole segment (it contains the question); other segments from the first half (`summary_frac` 0.5) |
| carried recurrent state | GDN / KDA / GKA state flows across segments with gradient; memory and sensory positions are read-only for the recurrent layers |
| episodic re-read | the past is cut into 128-token chunks, scored with the backbone's own attention queries/keys ("probe"); 12 top chunks + their successors (≤ 24 chunks, ≤ 3,072 tokens), adjacent chunks merged, re-read in front of the final segment |
| probe key index | int8 keys of a few chosen heads (4B: 1 head; 0.8B: 4; GDN: 1; KDA: 3; GKA: 1), selected on training data |
| training only | teacher forcing of the evidence chunk (p = 0.5) on synthetic samples |
| **no lexical retrieval** | selection never looks at the question text or token strings: it uses only learned representations and attention scores |

**Memory-capped 0.8B variant (v2.2-lite):** the same 0.8B checkpoint with a pre-registered test-time cap of 2 probe
heads and 12 re-read chunks. It is used for the memory-matched RULER comparison at 0.8B, because uncapped v2.2
exceeds SWA-8K's state beyond 32K.

### 2.3 Baselines

| backbone | baseline the study requires HMT to beat | references |
|---|---|---|
| Qwen3.5-4B | **SWA-6K**: sliding-window attention (window 6,144 on the attention layers; recurrent layers unchanged), state 253 MB ≥ HMT's | SWA-8K (320 MB), full attention |
| Qwen3.5-0.8B | **SWA-8K** (120 MB ≥ v2.2-lite's state up to 128K) | SWA-16K (test-time window on the full-attention checkpoint), SWA-2K, full attention |
| GDN / KDA / GKA | **the same SSM**, fine-tuned identically without HMT | — |

**Memory matching** is on *persistent inference state*: what is held between prefill and decoding (KV caches,
recurrent states, carried states, probe index, final-segment KV), measured with `bench_efficiency.py` on MI210.
Transient prefill peak is reported separately (§6). Each SWA baseline is a trained model: fine-tuned with its window,
on the same data and steps as HMT.

### 2.4 Training (identical for each HMT / baseline pair)

- **Data:** one mixture, the same for every run (per tokenizer; the 4B model reuses the 0.8B tokenization, which is
  identical). 12,000 samples, 145M tokens, mean 12.1K tokens, max 16K:
  - 40% LongAlign-10k (English);
  - 35% synthetic key–value retrieval over PG19 (the project's own templates, not the RULER generator);
  - 25% PG19 language-modelling windows.
- **Optimiser:** AdamW (0.9, 0.95), 30 warm-up steps, cosine to 10%, clip 1.0, bf16, gradient checkpointing, seed 0,
  global batch 16 samples.

| pair | steps (samples) | backbone lr | HMT-parameter lr |
|---|---|---|---|
| Qwen3.5-0.8B: HMT, SWA-8K, full attention | 500 (8,000) | 2e-5 (full FT) | 2e-4 |
| Qwen3.5-4B: HMT, SWA-6K, SWA-8K, full attention | 250 (4,000) | 1e-4 (LoRA) | 2e-4 |
| GDN / KDA / GKA: HMT vs the SSM | 300 (4,800) | 2e-5 (full FT) | 2e-4 |

Trainable parameters at 4B: HMT 44.9M (30.5M LoRA + 14.4M HMT modules: memory, recall, probe) vs 30.5M LoRA for the SWA and
full-attention arms. Training compute: HMT 17.5 GPU-h vs SWA 8.9 GPU-h (original multi-GPU runs, before the allocator fix).

### 2.5 Evaluation protocol

- **RULER NIAH:** held-out `test` split (generation seed 7). 8 tasks: niah_single_1/2/3, niah_multikey_1/2/3,
  niah_multivalue, niah_multiquery. Score = mean over tasks.
  - 0.8B and SSMs: 50 samples per task (400 items per length) at 4K–128K.
  - 4B: 25 per task (200 items) at 4K / 16K / 64K / 128K.
  - Replication: GDN was re-run on an independently generated `test2` split (seed 13).
- **LongBench v1:** 16 English tasks; items overlapping the LongAlign training data are excluded.
- **LongBench-E:** held-out splits drawn for this study, with no item, question or document prefix shared between
  them or with the tuning splits:
  - `e_test`: 12 tasks, 881 items;
  - `e_confirm`: 10 tasks × 3 length buckets × 20 = 600;
  - `e_confirm2`: 9 tasks × 3 × 20 = 539.

  Each split is scored overall and by input length (<4K, 4–8K, ≥8K words).
- **Metrics:** official LongBench metrics (F1, ROUGE-L, classification / retrieval / count accuracy, code
  edit-similarity). RULER uses exact match of the needle values.
- **Statistics:** paired differences on identical items, with 95% bootstrap CIs (seed 0). LongBench resamples items within
  each task and averages over tasks (1,000 resamples; 10,000 for the pre-registered primary comparison). RULER resamples
  items (2,000 resamples).
- **Protocol:** v2.2 and its configurations were pre-registered (`hmt2/preregistered.json`) before the held-out runs.
  Every held-out arm was evaluated once. Tuning used separate dev splits.

---

## 3. RULER NIAH results

### 3.1 Qwen3.5-4B (25 samples/task, 200 items per length)

| model | 4K | 16K | 64K | 128K |
|---|---|---|---|---|
| **HMT v2.2** | 99.1 [98,100] | 98.5 [97,100] | 97.1 [95,98] | 92.5 [89,95] |
| SWA-6K (memory-matched) | 99.0 [98,100] | 38.6 [33,45] | 7.5 [4,11] | 4.5 [2,7] |
| SWA-8K | 99.1 [98,100] | 50.6 [44,57] | 10.6 [7,14] | 5.0 [2,8] |
| full attention (reference) | 99.9 [100,100] | 99.1 [98,100] | 99.0 [98,100] | 98.5 [98,99] |

| paired difference | 4K | 16K | 64K | 128K |
|---|---|---|---|---|
| HMT − SWA-6K | +0.1 [−1,+1] | **+59.9 [+54,+66]** | **+89.6 [+86,+93]** | **+88.0 [+84,+92]** |
| HMT − SWA-8K | +0.0 [−1,+1] | **+47.9 [+42,+54]** | **+86.5 [+82,+90]** | **+87.5 [+83,+92]** |
| HMT − full attention | −0.8 [−1,−0] | −0.6 [−2,+1] | −1.9 [−4,−0] | −6.0 [−9,−3] |

State (MB), HMT / SWA-6K: 191 / 253 (4K–8K), 193 / 253 (16K), 223 / 253 (64K), 226 / 253 (128K).

### 3.2 Qwen3.5-0.8B (50 samples/task, 400 items per length)

| model | 4K | 8K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|---|
| **HMT v2.2-lite** (memory-capped) | 96.6 [96,98] | 83.1 [80,86] | 84.2 [82,86] | 76.9 [75,79] | 64.1 [61,67] | 74.5 [72,77] |
| **HMT v2.2** (uncapped) | 97.6 [97,98] | 92.5 [90,94] | 91.0 [89,93] | 86.9 [84,89] | 76.7 [74,80] | 80.1 [78,83] |
| SWA-8K (memory-matched) | 94.0 [92,96] | 90.5 [88,93] | 44.1 [40,49] | 24.9 [21,29] | 10.2 [8,13] | 5.8 [4,8] |
| SWA-16K (test-time window, reference) | 98.1 [97,99] | 97.2 [96,98] | 96.3 [96,97] | 48.9 [45,53] | 23.7 [20,28] | 9.9 [7,13] |
| SWA-2K (less state than HMT) | 57.0 [54,60] | 40.2 [37,43] | 29.2 [27,32] | 22.2 [20,24] | 15.1 [14,16] | 13.8 [13,15] |
| full attention (reference) | 97.8 [97,98] | 97.4 [97,98] | 96.3 [96,97] | 94.1 [93,95] | 92.4 [91,94] | 92.4 [91,94] |

| paired difference | 4K | 8K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|---|
| v2.2-lite − SWA-8K | +2.6 [+0,+5] | −7.4 [−11,−4] | **+40.1 [+35,+45]** | **+52.0 [+48,+56]** | **+53.8 [+50,+58]** | **+68.7 [+66,+72]** |
| v2.2 − SWA-8K | +3.6 [+2,+6] | +2.0 [−1,+5] | **+46.9 [+42,+52]** | **+62.0 [+57,+66]** | **+66.4 [+63,+70]** | **+74.2 [+71,+77]** |
| v2.2 − SWA-16K | −0.5 [−2,+1] | −4.7 [−7,−3] | −5.3 [−7,−3] | **+38.0 [+33,+43]** | **+53.0 [+48,+58]** | **+70.2 [+67,+74]** |
| v2.2 − full attention | −0.2 [−1,+1] | −4.9 [−7,−3] | −5.3 [−7,−3] | −7.2 [−10,−4] | −15.7 [−19,−13] | −12.4 [−15,−9] |

State (MB) at 8K / 16K / 32K / 64K / 128K:
- v2.2-lite: 68 / 73 / 78 / 91 / 117.
- v2.2: 77 / 88 / 101 / 125 / 174.
- SWA-8K: 120 at every length.

v2.2-lite therefore holds less state than SWA-8K at every length. Uncapped v2.2 holds less up to 32K and more at 64K+.

### 3.3 Recurrent backbones: SSM + HMT vs the SSM (50 samples/task, 400 items per length)

| model | 4K | 8K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|---|
| **GDN + HMT** | 57.8 [56,60] | 50.8 [48,53] | 53.0 [50,56] | 45.7 [43,48] | 50.7 [48,53] | 46.1 [43,49] |
| GDN | 60.7 [59,63] | 47.9 [45,51] | 34.0 [31,37] | 17.0 [15,19] | 15.4 [14,18] | 10.4 [8,12] |
| **KDA + HMT** | 56.4 [54,59] | 53.4 [51,56] | 48.4 [46,51] | 43.6 [41,46] | 42.7 [40,46] | 36.9 [34,40] |
| KDA | 55.6 [53,58] | 48.8 [46,51] | 33.2 [31,36] | 17.9 [16,20] | 15.2 [14,17] | 12.8 [11,14] |
| **GKA + HMT** | 34.0 [32,36] | 30.9 [29,33] | 28.6 [26,31] | 21.1 [19,23] | 27.8 [25,30] | 26.3 [24,28] |
| GKA | 32.9 [31,35] | 26.9 [25,29] | 20.1 [18,22] | 12.1 [10,14] | 10.3 [8,12] | 3.7 [2,5] |

| paired difference | 4K | 8K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|---|
| GDN + HMT − GDN | −2.9 [−5,−1] | +2.8 [+0,+5] | **+19.0 [+16,+23]** | **+28.7 [+26,+32]** | **+35.3 [+32,+38]** | **+35.6 [+32,+39]** |
| GDN, replication split `test2` | −2.8 [−5,−1] | **+8.0 [+5,+11]** | **+19.7 [+16,+23]** | **+25.9 [+22,+29]** | **+35.2 [+32,+38]** | **+38.9 [+36,+42]** |
| KDA + HMT − KDA | +0.8 [−2,+3] | **+4.6 [+2,+8]** | **+15.1 [+12,+18]** | **+25.6 [+22,+29]** | **+27.4 [+24,+31]** | **+24.1 [+21,+27]** |
| GKA + HMT − GKA | +1.1 [−1,+3] | **+4.0 [+2,+6]** | **+8.6 [+6,+11]** | **+9.1 [+7,+12]** | **+17.4 [+15,+20]** | **+22.6 [+20,+25]** |

The SSM comparison is "with vs without HMT", not memory-matched. HMT adds state: GDN + HMT holds 113–143 MB at
8K–128K vs GDN's constant 52 MB (§6). KDA and GKA state was not measured.

### 3.4 Per-task RULER at 128K

| model | single_1 | single_2 | single_3 | multikey_1 | multikey_2 | multikey_3 | multivalue | multiquery | avg |
|---|---|---|---|---|---|---|---|---|---|
| **Qwen3.5-4B HMT v2.2** | 100 | 100 | 100 | 100 | 72 | 88 | 82 | 98 | 92.5 |
| Qwen3.5-4B SWA-6K | 0 | 8 | 0 | 4 | 4 | 12 | 5 | 3 | 4.5 |
| Qwen3.5-4B full attention | 100 | 100 | 100 | 100 | 100 | 100 | 90 | 98 | 98.5 |
| **Qwen3.5-0.8B HMT v2.2-lite** | 100 | 96 | 92 | 84 | 8 | 88 | 52.5 | 75.5 | 74.5 |
| Qwen3.5-0.8B SWA-8K | 4 | 6 | 0 | 8 | 6 | 10 | 7 | 5.5 | 5.8 |
| Qwen3.5-0.8B full attention | 100 | 100 | 100 | 100 | 100 | 92 | 63 | 84.5 | 92.4 |
| **GDN + HMT** | 100 | 84 | 66 | 44 | 0 | 0 | 39.5 | 35 | 46.1 |
| GDN | 66 | 8 | 0 | 4 | 0 | 0 | 3 | 2.5 | 10.4 |
| **KDA + HMT** | 100 | 60 | 28 | 40 | 0 | 0 | 41 | 26 | 36.9 |
| KDA | 92 | 6 | 0 | 0 | 0 | 0 | 2 | 2.5 | 12.8 |
| **GKA + HMT** | 100 | 76 | 0 | 12 | 0 | 0 | 12 | 10.5 | 26.3 |
| GKA | 20 | 4 | 0 | 2 | 0 | 0 | 2 | 1.5 | 3.7 |

Hardest for HMT: multikey_2, where distractor keys sit in the same chunks as the needle, so the 1.3B recurrent models
score 0 with or without HMT. On the SSMs, HMT mainly fixes the single-needle and multivalue tasks.

---

## 4. LongBench results

### 4.1 Qwen3.5-4B

**LongBench v1** (16 English tasks, contaminated items excluded)

| model | single-doc QA | multi-doc QA | summarization | few-shot | synthetic | code | **avg** |
|---|---|---|---|---|---|---|---|
| **HMT v2.2** | 41.47 | 45.45 | 27.90 | 69.43 | 23.75 | 62.10 | **45.28** |
| SWA-6K (memory-matched) | 37.67 | 43.01 | 26.52 | 67.47 | 28.50 | 65.55 | 44.51 |
| SWA-8K | 38.55 | 45.03 | 27.13 | 70.17 | 36.25 | 66.75 | 46.79 |
| full attention (reference) | 45.41 | 45.99 | 28.75 | 69.78 | 57.00 | 64.05 | 50.74 |

**LongBench-E** (held-out splits; task average and by input length in words)

| split | model | avg | <4K | 4–8K | ≥8K |
|---|---|---|---|---|---|
| e_test (881) | **HMT v2.2** | 50.92 | 55.40 | 48.40 | 48.32 |
| | SWA-6K | 51.95 | 56.37 | 51.88 | 47.29 |
| | SWA-8K | 55.08 | 59.33 | 53.70 | 51.84 |
| | full attention | 56.06 | 58.03 | 53.97 | 56.39 |
| e_confirm (600) | **HMT v2.2** | 47.98 | 51.21 | 46.93 | 45.80 |
| | SWA-6K | 48.09 | 52.52 | 48.69 | 43.05 |
| | SWA-8K | 48.84 | 53.30 | 48.20 | 45.01 |
| e_confirm2 (539) | **HMT v2.2** | 42.84 | 54.42 | 39.59 | 34.54 |
| | SWA-6K | 45.30 | 49.90 | 47.28 | 38.72 |
| | SWA-8K | 48.40 | 52.12 | 51.80 | 41.30 |

By category on LongBench-E (e_confirm / e_confirm2 have no single-doc QA task):

| split | model | single-doc QA | multi-doc QA | summarization | few-shot | synthetic | code |
|---|---|---|---|---|---|---|---|
| e_test | **HMT v2.2** | 47.89 | 51.97 | 29.23 | 67.47 | 40.00 | 59.15 |
| | SWA-6K | 48.86 | 49.02 | 27.44 | 63.44 | 50.67 | 65.00 |
| | SWA-8K | 48.49 | 53.36 | 28.70 | 66.44 | 58.66 | 65.83 |
| | full attention | 51.63 | 53.80 | 29.66 | 68.26 | 64.67 | 60.04 |
| e_confirm | **HMT v2.2** | — | 55.72 | 28.45 | 57.87 | 41.66 | 56.20 |
| | SWA-6K | — | 48.70 | 26.91 | 57.21 | 45.84 | 61.79 |
| | SWA-8K | — | 49.23 | 28.09 | 56.86 | 47.50 | 62.51 |
| e_confirm2 | **HMT v2.2** | — | 47.70 | 27.64 | 41.64 | 37.50 | 59.10 |
| | SWA-6K | — | 49.08 | 26.75 | 34.03 | 45.83 | 65.19 |
| | SWA-8K | — | 46.61 | 27.98 | 40.02 | 53.34 | 69.89 |

**Paired differences** (task-averaged; overall | <4K / 4–8K / ≥8K words)

| comparison | split | overall | <4K | 4–8K | ≥8K |
|---|---|---|---|---|---|
| HMT − SWA-6K | LongBench v1 | +0.77 [−0.36, +1.87] | | | |
| | e_test | −1.04 [−3.26, +1.07] | −0.97 [−4.27, +2.57] | −3.48 [−7.15, −0.07] | +1.03 [−4.10, +5.79] |
| | e_confirm | −0.10 [−2.60, +2.29] | −1.31 [−4.95, +2.11] | −1.75 [−6.34, +3.11] | +2.75 [−1.97, +8.09] |
| | e_confirm2 | −2.47 [−5.43, +0.45] | +4.52 [+0.82, +8.30] | −7.69 [−13.36, −2.24] | −4.18 [−9.44, +1.00] |
| | pooled 3 E-splits (2,020 items)* | −1.15 [−2.61, +0.32] | +0.52 [−1.54, +2.53] | **−4.15 [−6.78, −1.57]** | +0.07 [−2.91, +2.97] |
| HMT − SWA-8K | LongBench v1 | −1.51 [−2.59, −0.45] | | | |
| | e_test | −4.16 [−6.14, −2.09] | −3.93 [−6.95, −0.69] | −5.30 [−8.88, −1.75] | −3.52 [−8.97, +1.37] |
| | e_confirm | −0.86 [−3.41, +1.79] | −2.09 [−6.05, +1.71] | −1.27 [−5.56, +2.65] | +0.79 [−3.98, +5.78] |
| | e_confirm2 | −5.56 [−8.47, −2.78] | +2.30 [−1.69, +6.35] | −12.21 [−17.44, −7.06] | −6.77 [−11.70, −1.90] |
| HMT − full attention | LongBench v1 | −5.47 [−6.41, −4.49] | | | |
| | e_test | −5.15 [−7.03, −3.33] | −2.63 [−5.78, +0.55] | −5.57 [−8.94, −2.22] | −8.06 [−12.29, −4.18] |

\* Exploratory (not pre-registered): (split, task)-stratified bootstrap, 10,000 resamples.

**Where the differences come from (HMT − SWA-6K, per task, consistent across the three E-splits):**
- HMT is better on summarization (gov_report +1.0 to +2.4; multi_news +0.7 to +1.4; samsum +1.3 to +7.6).
- HMT is worse on code completion (lcc −6.4 to −8.2; repobench-p −3.5 to −5.8) and passage counting (−6.7 to −14.7).
- The multi-hop QA tasks swing either way (hotpotqa −2.4 to +11.1; 2wikimqa −1.8 to +8.3).

Per task, HMT − SWA-6K (points):

| task | e_test | e_confirm | e_confirm2 |
|---|---|---|---|
| qasper | −1.0 | — | — |
| hotpotqa | −2.4 | +11.1 | −1.0 |
| 2wikimqa | +8.3 | +2.9 | −1.8 |
| gov_report | +2.2 | +2.4 | +1.0 |
| multi_news | +1.4 | +0.7 | +0.8 |
| trec | +4.0 | 0.0 | — |
| triviaqa | +2.8 | — | — |
| samsum | +5.3 | +1.3 | +7.6 |
| passage_count | −14.7 | −11.7 | −6.7 |
| passage_retrieval_en | −6.7 | +3.3 | −10.0 |
| lcc | −8.2 | −7.1 | −6.4 |
| repobench-p | −3.5 | −4.1 | −5.8 |

Reading: at an equal KV budget, HMT answers from a 2K contiguous segment plus ≤ 3K re-read tokens, while SWA-6K sees 6K
contiguous tokens. Where local context dominates (code, 4–8K-word inputs), the contiguous window wins.

### 4.2 Qwen3.5-0.8B

| model | single-doc QA | multi-doc QA | summarization | few-shot | synthetic | code | **v1 avg** | **e_test avg** | e_test <4K / 4–8K / ≥8K |
|---|---|---|---|---|---|---|---|---|---|
| **HMT v2.2** | 25.46 | 25.35 | 23.21 | 59.17 | 5.00 | 31.38 | **29.52** | **29.68** | 28.56 / 29.63 / 29.77 |
| SWA-8K (memory-matched) | 21.49 | 19.83 | 22.82 | 59.35 | 3.75 | 35.70 | 28.09 | 29.91 | 29.94 / 30.79 / 28.18 |
| full attention (reference) | 25.85 | 20.56 | 23.27 | 59.63 | 2.25 | 36.64 | 29.11 | 28.93 | 27.48 / 30.23 / 28.27 |

(Category columns are LongBench v1.)

| comparison | LongBench v1 | e_test overall | <4K / 4–8K / ≥8K |
|---|---|---|---|
| HMT − SWA-8K | **+1.44 [+0.59, +2.31]** | −0.23 [−2.01, +1.41] | −1.39 / −1.16 / +1.59 (all n.s.) |
| HMT − full attention | +0.42 [−0.43, +1.24] | +0.75 [−0.90, +2.26] | +1.08 / −0.60 / +1.49 (all n.s.) |
| v2.2-lite − SWA-8K | +0.88 [+0.10, +1.79] | −0.84 [−2.63, +0.78] | |

---

## 5. Validation metrics at the end of training (held-out slices of the training distribution)

| model | LongAlign loss | PG19 loss 8K / 16K / 32K | synthetic retrieval exact 8K / 16K / 32K |
|---|---|---|---|
| **Qwen3.5-4B HMT v2.2** | 0.954 | 2.436 / 2.453 / 2.484 | 0.92 / 0.88 / 0.79 |
| Qwen3.5-4B SWA-6K | 1.017 | 2.375 / 2.382 / 2.384 | 0.85 / 0.40 / 0.13 |
| Qwen3.5-4B SWA-8K | 0.986 | 2.372 / 2.378 / 2.377 | 1.00 / 0.54 / 0.21 |
| Qwen3.5-4B full attention | 0.846 | 2.369 / 2.370 / 2.354 | 1.00 / 1.00 / 1.00 |
| **Qwen3.5-0.8B HMT v2.2** | 1.316 | 2.943 / 2.924 / 2.956 | 0.98 / 1.00 / 0.94 |
| Qwen3.5-0.8B SWA-8K | 1.344 | 2.877 / 2.860 / 2.857 | 1.00 / 0.56 / 0.23 |
| Qwen3.5-0.8B full attention | 1.196 | 2.866 / 2.843 / 2.824 | 1.00 / 1.00 / 1.00 |
| **GDN + HMT** | 1.770 | 2.664 / 2.421 / 2.544 | 0.85 / 0.83 / 0.92 |
| GDN | 1.800 | 2.663 / 2.422 / 2.547 | 0.92 / 0.83 / 0.81 |
| **KDA + HMT** | 1.605 | 2.467 / 2.499 / 2.449 | 0.96 / 0.85 / 0.75 |
| KDA | 1.621 | 2.465 / 2.498 / 2.449 | 0.98 / 0.94 / 0.75 |
| **GKA + HMT** | 2.224 | 2.982 / 2.699 / 2.836 | 0.83 / 0.73 / 0.75 |
| GKA | 2.243 | 2.988 / 2.705 / 2.843 | 0.73 / 0.69 / 0.75 |

Observations:
- HMT keeps in-distribution LM quality on the SSMs: PG19 loss is within 0.003 for GDN and KDA, and 0.006–0.007 lower
  for GKA.
- On the Qwen models, PG19 loss is 0.06–0.10 higher than SWA: HMT's segments give a shorter local attention
  context.
- Synthetic retrieval beyond the window is HMT's strength on Qwen; on the SSMs the in-distribution synthetic set shows
  no consistent gap (RULER, out of distribution, does).

---

## 6. Efficiency

All measurements are on one MI210 in bf16, with random token ids, over prefill plus 32 greedy decode tokens.
"State" is the persistent inference state (§2.3); "peak extra" is the transient prefill peak above the weights.

### 6.1 Qwen3.5-4B

| | 8K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|
| **HMT v2.2** state (MB) | 191 | 193 | 200 | 223 | 226 |
| SWA-6K state | 253 | 253 | 253 | 253 | 253 |
| SWA-8K state | 320 | 320 | 320 | 320 | 320 |
| full attention state | 320 | 589 | 1,126 | 2,199 | 4,347 |
| **HMT v2.2** latency (s) | 3.2 | 4.7 | 7.5 | 13.2 | 24.6 |
| SWA-6K latency | 2.2 | 3.4 | 5.6 | 10.2 | 19.2 |
| SWA-8K latency | 2.3 | 3.4 | 5.7 | 10.3 | 19.6 |
| full attention latency | 2.2 | 3.5 | 6.9 | 16.6 | 47.3 |
| **HMT v2.2** peak extra (GB) | 0.64 | 0.80 | 1.86 | 2.13 | 2.30 |
| SWA-6K peak extra | 0.96 | 1.19 | 1.19 | 1.19 | 1.19 |
| full attention peak extra | 1.26 | 1.71 | 2.91 | 5.32 | 10.15 |

HMT's measured state depends on how many selected chunks overlap. Its analytic worst case (24 distinct re-read chunks)
is 226–251 MB, so SWA-6K is matched to HMT, not larger.

### 6.2 Qwen3.5-0.8B

| | 8K | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|---|
| **HMT v2.2** state (MB) | 77 | 88 | 101 | 125 | 174 | 279 |
| **HMT v2.2-lite** state | 68 | 73 | 78 | 91 | 117 | 170 |
| SWA-8K state | 120 | 120 | 120 | 120 | 120 | 120 |
| full attention state | 120 | 221 | 422 | 825 | 1,630 | 3,241 |
| **HMT v2.2** latency (s) | 1.7 | 2.1 | 2.9 | 4.7 | 8.2 | 15.2 |
| SWA-8K latency | 1.3 | 1.7 | 2.5 | 4.1 | 7.4 | 13.9 |
| full attention latency | 1.3 | 1.7 | 2.8 | 6.5 | 17.6 | 56.5 |
| **HMT v2.2** peak extra (GB) | 0.35 | 0.46 | 1.08 | 1.23 | 1.30 | 1.43 |
| SWA-8K peak extra | 0.68 | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 |
| full attention peak extra | 0.68 | 0.96 | 1.70 | 3.18 | 6.13 | 12.03 |

### 6.3 Gated DeltaNet 1.3B

| | 8K | 16K | 32K | 64K | 128K | 256K |
|---|---|---|---|---|---|---|
| **GDN + HMT** state (MB) | 114 | 113 | 117 | 126 | 143 | 176 |
| GDN state | 52 | 52 | 52 | 52 | 52 | 52 |
| **GDN + HMT** latency (s) | 2.0 | 2.5 | 3.5 | 5.5 | 9.4 | 17.2 |
| GDN latency | 1.6 | 1.9 | 2.4 | 3.5 | 5.6 | 10.0 |
| **GDN + HMT** peak extra (GB) | 0.46 | 0.54 | 1.27 | 1.45 | 1.58 | 1.85 |
| GDN peak extra | 0.60 | 0.63 | 0.63 | 0.63 | 0.63 | 0.63 |

### 6.4 Complexity

| method | inference state | measured state growth per 1K tokens | prefill compute |
|---|---|---|---|
| full attention | O(n) KV cache | 32.8 MB (4B), 12.3 MB (0.8B) | O(n²) |
| SWA-W | O(W), constant | 0 | O(n·W) |
| **HMT v2.2** (hybrid) | O(L + r) KV + O(n) int8 probe index | 0.29 MB (4B), 0.80 MB (0.8B v2.2), 0.40 MB (0.8B lite) | O(n·(L + r)) + summary pass (+50% tokens) |
| SSM | O(1) recurrent state | 0 | O(n) |
| **SSM + HMT** | O(1) + O(n) int8 probe index | 0.25 MB (GDN) | O(n) + summary pass |

Notes:
- L = segment length (2,048) and r = re-read tokens (≤ 3,072) are fixed, so HMT's attention KV is constant in
  context length.
- HMT's only linearly growing term is the int8 key index of the chosen probe heads: 258 B per token at 4B, 0.8% of
  full attention's per-token KV.

### 6.5 Training cost (Qwen3.5-4B LoRA, one MI210, identical samples)

| model | tokens / s | relative cost per token |
|---|---|---|
| SWA-6K | 2,111 | 1.00 |
| **HMT v2.2** | 1,294 | 1.63 |
| **HMT v2.2**, summary pass without autograd (opt-in flag; identical forward) | 1,610 | 1.31 |

Where HMT's extra time goes:
- One training step (2 samples, 28.3K tokens, one GPU) takes 21.9 s for HMT vs 13.4 s for SWA-6K.
  - HMT forward 6.8 s: summary pass 1.8, segment passes 3.4, final segment 1.1, episodic selection 0.2, loss 0.3.
  - HMT backward 15.1 s, including checkpoint recomputation.
  - SWA-6K: forward 3.7 s, backward 9.7 s.
  - Kernel mix (HMT): GEMMs 57% of GPU time, dtype copies and casts ~14%, GDN ~12%, flash attention ~6%.
- Multi-GPU training with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments` was about 3× slower per GPU for every model
  (GEMMs ~5× slower per call under RCCL). The default allocator removes this with identical losses.

---

## 7. Caveats and disclosures

- **Memory matching** is on persistent inference state, not on transient prefill peak. HMT's peak is about 2× SWA's
  at 4B / 128K (2.30 vs 1.19 GB). It is still 4.4× below full attention's.
- **State definition v3:** the probe query pass's capture buffers (33.6 MB at 4B) used to be pinned until decoding.
  Since 2027-01-02 they are freed (outputs unchanged) and every arm was re-measured. Earlier reports showed HMT 4B
  state as 238–258 MB, GDN + HMT as 155–187 MB, and 0.8B v2.2-lite at 128K as 127 MB.
- **HMT state is measured on random token ids** and depends on how many selected chunks overlap; use the analytic
  worst case (§6.1) for a bound.
- **The SWA-6K baseline (4B) was registered after the 4B LongBench v1 result** (HMT vs SWA-8K) had been seen. The
  original SWA-8K pairing rested on estimates that measurement later contradicted. Both SWA sizes are reported.
- **Training differences inside each pair:**
  - HMT trains its new parameters at 2e-4: 10× the backbone lr at 0.8B and on the SSMs, 2× the LoRA lr at 4B.
  - Only HMT gets evidence teacher forcing.
  - The synthetic slice of the training mixture is NIAH-like, so RULER is closer to in-distribution for HMT's
    retrieval training. The baselines see the same data.
- **4B LoRA merge:** PEFT merges the fp32 LoRA delta into bf16 weights, so 16–28% of adapted entries stay unchanged
  (delta below half a bf16 ulp). The effect is symmetric across arms (unchanged fraction SWA 0.28 / 0.19 / 0.28 vs
  HMT 0.26 / 0.18 / 0.27), and every 4B arm uses the same merge.
- **Compute:** HMT had more trainable parameters (14.4M extra) and about 2× the training GPU-hours of SWA at 4B. Both are
  inherent to the method and were pre-registered. No amount of extra SWA parameters lets an 8K window reach 128K
  evidence.
- **GKA** is not a released checkpoint: it is converted from GDN-1.3B. KDA and GKA inference memory was not measured.
- **4B RULER** uses 25 samples per task (the other backbones 50) and four lengths.
- **LongBench-E overlap and size:** qasper has 56 e_test items instead of 75.
  - Test and dev item IDs are disjoint, but a few documents are shared: in qasper, 10 test items share a paper with
    dev; 5 triviaqa test questions appear in dev_small; gov_report and repobench-p share 1 document each.
  - In e_confirm, 39 of 60 2wikimqa items and 20 of 60 repobench-p items share a passage (≥ 300 characters) with
    earlier splits.
- **Pooled LongBench-E analysis** (§4.1, starred row) is exploratory.
- **Full-attention 4B at 128K:** its efficiency row comes from an earlier measurement run (the re-run hit a GPU with
  leaked memory). Its state is deterministic; its latency may be 3–10% pessimistic relative to the other rows.

---

## 8. Work in progress (not part of the results above)

- **HMT v2.5, memory-matched re-read:** v2.2 re-reads only 17–20 distinct chunks (~70–75% of SWA-6K's state). v2.5
  fills the re-read up to exactly SWA-6K's state (measured 251–257 vs 253 MB). It targets the 4–8K LongBench gap.
  Both the trained and the inference-only version are pre-registered, with acceptance on the pooled LongBench-E
  splits vs SWA-6K. Training and dev evaluation are running.
- **Training efficiency:** a 125-step "fast recipe" (half the samples; summary pass without autograd) is under
  test, with non-inferiority criteria declared before training. Observed throughput is ~2,950 tokens/s on 2 GPUs,
  against 789 for the original v2.2 run.
- **Inference speed:** profiling shows HMT's 4B prefill at 128K as:
  - segment passes 15.8 s (already faster than SWA-6K's whole prefill, 17.6 s);
  - summary pass 6.6 s;
  - final pass 0.9 s;
  - episodic scoring 0.1 s.

  HMT-specific kernels are next.

---

## 9. Artifacts

- Code: `hmt2/` on branch `v2-dev`.
- Pre-registration: `hmt2/preregistered.json`.
- Experiment log: `hmt2/EXPERIMENTS.md`.
- Generated tables: `$HMT_WORK/results/REPORT.md`, produced by `python -m hmt2.report`.
- Figures: `$HMT_WORK/results/figs/`, produced by `hmt2/progress_figs.py`.
- Raw evaluation outputs: `$HMT_WORK/results/{ruler_test,longbench,longbench_e*,efficiency}/<run>/`.
- Training logs: `$HMT_WORK/logs/<run>/`.
- `HMT_WORK = /home/oswaldhe/hmt_work`.
