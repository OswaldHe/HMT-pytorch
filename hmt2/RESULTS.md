# HMT v2 results (held-out splits)

## Scope of the claims

All numbers below are paired differences on the same held-out items, with 95% bootstrap CIs, taken from the tables
further down. "Memory-matched" means equal persistent inference state. The pre-registered HMT model is **v2.2** at
every size. **v2.2-lite** is the same 0.8B v2.2 checkpoint run with a pre-registered test-time cap: 2 probe heads and
12 re-read chunks.

**Where HMT is better: RULER NIAH beyond the attention window**
- **Qwen3.5-4B, v2.2 vs SWA-6K** (state 238-258 vs 253 MB, within 2%):
  - 16K / 64K / 128K: +59.9 / +89.6 / +88.0
  - 4K: tie, +0.1 [-1, +1]
- **Qwen3.5-0.8B vs SWA-8K** (120 MB):
  - v2.2 at 16K / 32K, where it holds less state (100 / 110 MB): +46.9 / +62.0
  - v2.2-lite, up to 64K, holding at most SWA-8K's state: +40.1 / +52.0 / +53.8 at 16K / 32K / 64K
  - v2.2-lite at 128K, holding 6% more state: +68.7
- **SSMs vs the same SSM fine-tuned on the same data and steps:**
  - 128K gains: +35.6 (GDN), +24.1 (KDA), +22.6 (GKA)
  - significant from 16K on for all three; at 8K significant for KDA and GKA, marginal for GDN (+2.8 [+0.3, +5.4])
  - at 4K: GDN loses -2.9 [-5, -1]; KDA +0.8 and GKA +1.1 are ties
  - HMT adds state: GDN+HMT holds 155-187 MB at 8K-128K vs GDN's 52 MB, 3.0-3.6x. KDA and GKA state was not
    measured. The SSM comparison is "SSM with HMT vs the SSM itself", as the study defines it, not a
    memory-matched one.

**Where HMT ties memory-matched SWA: LongBench (natural tasks)**
- **4B, v2.2 vs SWA-6K:**
  - LongBench v1: +0.77 [-0.36, +1.87]
  - LongBench-E e_test: -1.04 [-3.26, +1.07], including a significant loss in the 4-8K bucket, -3.48 [-7.15, -0.07]
  - fresh e_confirm: -0.10 [-2.60, +2.29]
- **0.8B, v2.2 vs SWA-8K:**
  - LongBench v1: +1.44 [+0.59, +2.31]
  - LongBench-E e_test: -0.23 [-2.01, +1.41], so the v1 win did not replicate

**Where HMT loses**
- **0.8B RULER at 8K** (inside SWA-8K's window): v2.2-lite vs SWA-8K -7.4 [-11, -4] (lite 80 vs 120 MB). v2.2
  vs SWA-8K is +2.0 [-1, +5], a tie.
- **4B vs SWA-8K** (24-34% more state: 320 vs 238-258 MB):
  - LongBench v1: -1.51 [-2.59, -0.45]
  - e_test: -4.16 [-6.14, -2.09]
  - e_confirm: -0.86 [-3.41, +1.79], not significant
- **vs full attention** (not a target of this study; reported for reference):
  - 4B: LongBench v1 -5.47, e_test -5.15; RULER -0.8 / -0.6 / -1.9 / -6.0 at 4K / 16K / 64K / 128K
  - 0.8B: RULER -4.9 to -15.7 at 8K-128K; LongBench ties (v1 +0.42, e_test +0.75)
- **Speed and peak memory vs SWA** (4B, MI210):
  - HMT v2.2 is 1.3-1.4x slower than SWA-6K (128K: 25.6 vs 19.8 s; 8K: 3.5 vs 2.5 s).
  - Its transient peak is 1.9x SWA-6K's (2.30 vs 1.19 GB at 128K).

**The post-hoc v2.4 failed and was not adopted.** v2.4 used a 4K local segment and 8 re-read chunks. It was chosen on
dev_small, using an inference-only proxy on the v2.2 checkpoint. Trained from scratch, it lost its pre-registered
acceptance test on e_confirm:

| comparison on e_confirm | result |
|---|---|
| vs SWA-6K (primary) | -4.81 [-7.48, -2.46] |
| vs v2.2 (secondary) | -4.71 [-7.01, -2.37] |
| vs SWA-8K (secondary) | -5.57 [-7.96, -3.07] |

The pre-registration named the primary comparison but set no pass threshold. The result is significantly negative,
so v2.4 fails under any threshold. It was also worse than v2.2 on e_test (-2.20), LongBench v1 (-3.73) and RULER at
128K (75.8 vs 92.5).

**Efficiency, 4B at 128K (MI210):**

| model | persistent state | prefill + decode time | peak memory |
|---|---|---|---|
| HMT v2.2 | 0.26 GB | 25.6 s | 2.30 GB |
| full attention | 4.35 GB | 47.3 s | 10.15 GB |
| SWA-6K | 0.25 GB | 19.8 s | 1.19 GB |

## Disclosures

- **Memory matching is on persistent inference state** (what is held between prefill and decoding), measured with
  `bench_efficiency.py`, not on transient prefill peak: HMT's peak is about 2x SWA-6K's at 4B / 128K (2.30 vs 1.19 GB).
  Under every paired RULER table, a state table gives HMT / baseline MB. A † marks cells where the baseline holds
  >2% less state than HMT.
  - 0.8B: HMT v2.2's wins over SWA-8K at 64K and 128K (136 and 185 MB vs 120 MB) are against an SWA with less
    state. The only larger-state comparator there is SWA-16K (221 MB), which is a test-time window on the
    full-attention checkpoint, not a trained SWA model. The pre-registered memory-capped v2.2-lite holds at most
    SWA-8K's state up to 64K, and 6% more at 128K.
  - 4B: SWA-6K (253 MB) is within 2% of HMT v2.2 (238-258 MB).
- **SWA-6K (4B) was registered after the 4B LongBench v1 result** (HMT vs SWA-8K = -1.51) had been seen. The original
  SWA-8K match rested on estimates that measurement later contradicted. Both SWA sizes are reported.
- **Training:**
  - Every HMT / baseline pair uses the same data, steps, batch, learning rates and seed (checkpoint `meta.json`).
  - HMT additionally trains its new parameters (memory, recall and probe modules) at `hmt_lr` = 2e-4. That is
    10x the backbone lr at 0.8B and on the SSMs (full fine-tuning at 2e-5), and 2x the LoRA lr at 4B.
  - HMT's segment recurrence with backpropagation through time costs about 2-2.6x the training compute of a baseline.
  - Only HMT gets evidence teacher forcing (p = 0.5, training only).
  - The mixture's synthetic slice (the project's own templates, not the RULER generator or its Paul Graham
    haystack) is NIAH-like, so RULER is closer to in-distribution for HMT's retrieval training. The baselines
    see the same slice.
- **SSMs:** GKA-1.3B is not a released checkpoint. It is converted from GDN-1.3B and primed
  (`models/gka-1.3B-from-gdn-init`). Inference memory was measured for GDN only, not for KDA or GKA. The SSM claims
  rest on RULER NIAH. Validation LM loss (PG19) ties with the SSM baselines.
- **LongBench-E split:**
  - Test and dev item IDs are disjoint, but a few documents are shared. In qasper, 10 test items share a paper
    with dev, 7 of them with dev_small. 5 triviaqa test questions appear in dev_small. gov_report and
    repobench-p share 1 document each.
  - qasper has 56 test items instead of 75.
  - The e_confirm split shares no item, question or document prefix (`md5(context[:2000])`) with dev_small or
    e_test. Some multi-passage items still share individual passages: 39 of 60 in 2wikimqa and 20 of 60 in
    repobench-p share a passage or code block of at least 300 characters.
- **Post-hoc variant:** `q4b_hmt_v24 (post-hoc)` (4K local segment, 8 re-read chunks, same 5,120-token attention
  budget as v2.2) was designed after v2.2's per-task e_test losses had been seen, and selected on dev_small. Its
  e_test, LongBench v1 and RULER numbers are a second look at those splits. Its acceptance test is e_confirm,
  pre-registered before any v2.4 result. The pre-registered headline model stays `q4b_hmt_v22`.
- **Never trained:** the pre-registered GDN v2.3, aimed at the 4K gap, was dropped at the user's request ("don't
  worry about the 4K gap") before it started. The RULER `test2` table (seed 13) is a GDN replication run for the
  4K-gap analysis.
- **Timestamps:** the registration times quoted inside `preregistered.json` notes are approximate. The git commit
  times are authoritative: the v2.4 spec in cc11779 (2027-01-01 14:06); the e_confirm split, its spec and the four
  e_confirm jobs in 44a05cb (15:34:58). Both predate every v2.4 result.
- **LongBench-E categories:** e_confirm has no single-doc QA task (qasper and triviaqa were dropped), shown as "—".

![RULER scaling](ruler_scaling.png)

### backbone: gdn
## RULER NIAH `test` split (50 samples/task, avg of 8 tasks, 95% CI)

| model | git | 4K | 8K | 16K | 32K | 64K | 128K | OOM |
|---|---|---|---|---|---|---|---|---|
| gdn_base_ft | 5bf8d69 | 60.7 [59,63] | 47.9 [45,51] | 34.0 [31,37] | 17.0 [15,19] | 15.4 [14,18] | 10.4 [8,12] | 0 |
| gdn_hmt_v22 | c2118fb | 57.8 [56,60] | 50.8 [48,53] | 53.0 [50,56] | 45.7 [43,48] | 50.7 [48,53] | 46.1 [43,49] | 0 |

### Paired differences (HMT - baseline, same test items, 95% bootstrap CI)

| pair | 4K | 8K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|---|
| gdn_hmt_v22 - gdn_base_ft | -2.9 [-5,-1] † | +2.8 [+0,+5] † | +19.0 [+16,+23] † | +28.7 [+26,+32] † | +35.3 [+32,+38] † | +35.6 [+32,+39] † |

Persistent inference state, HMT / baseline (MB; measured at the nearest benchmarked length >= L, the 4K column uses the 8K measurement). † in the table above = the baseline holds >2% less state than HMT at that length.

| pair | 4K | 8K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|---|
| gdn_hmt_v22 / gdn_base_ft | 155 / 52 | 155 / 52 | 157 / 52 | 161 / 52 | 170 / 52 | 187 / 52 |

### backbone: gka
## RULER NIAH `test` split (50 samples/task, avg of 8 tasks, 95% CI)

| model | git | 4K | 8K | 16K | 32K | 64K | 128K | OOM |
|---|---|---|---|---|---|---|---|---|
| gka_base_ft | 3ba71f7 | 32.9 [31,35] | 26.9 [25,29] | 20.1 [18,22] | 12.1 [10,14] | 10.3 [8,12] | 3.7 [2,5] | 0 |
| gka_hmt_v22 | 1368af8 | 34.0 [32,36] | 30.9 [29,33] | 28.6 [26,31] | 21.1 [19,23] | 27.8 [25,30] | 26.3 [24,28] | 0 |

### Paired differences (HMT - baseline, same test items, 95% bootstrap CI)

| pair | 4K | 8K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|---|
| gka_hmt_v22 - gka_base_ft | +1.1 [-1,+3] | +4.0 [+2,+6] | +8.6 [+6,+11] | +9.1 [+7,+12] | +17.4 [+15,+20] | +22.6 [+20,+25] |

### backbone: kda
## RULER NIAH `test` split (50 samples/task, avg of 8 tasks, 95% CI)

| model | git | 4K | 8K | 16K | 32K | 64K | 128K | OOM |
|---|---|---|---|---|---|---|---|---|
| kda_base_ft | c7f959d | 55.6 [53,58] | 48.8 [46,51] | 33.2 [31,36] | 17.9 [16,20] | 15.2 [14,17] | 12.8 [11,14] | 0 |
| kda_hmt_v22 | c7f959d | 56.4 [54,59] | 53.4 [51,56] | 48.4 [46,51] | 43.6 [41,46] | 42.7 [40,46] | 36.9 [34,40] | 0 |

### Paired differences (HMT - baseline, same test items, 95% bootstrap CI)

| pair | 4K | 8K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|---|
| kda_hmt_v22 - kda_base_ft | +0.8 [-2,+3] | +4.6 [+2,+8] | +15.1 [+12,+18] | +25.6 [+22,+29] | +27.4 [+24,+31] | +24.1 [+21,+27] |

### backbone: q08
## RULER NIAH `test` split (50 samples/task, avg of 8 tasks, 95% CI)

| model | git | 4K | 8K | 16K | 32K | 64K | 128K | OOM |
|---|---|---|---|---|---|---|---|---|
| q08_base_ft_full | 87545c6 | 97.8 [97,98] | 97.4 [97,98] | 96.3 [96,97] | 94.1 [93,95] | 92.4 [91,94] | 92.4 [91,94] | 0 |
| q08_base_ft_swa16k | e9f7a0a | 98.1 [97,99] | 97.2 [96,98] | 96.3 [96,97] | 48.9 [45,53] | 23.7 [20,28] | 9.9 [7,13] | 0 |
| q08_hmt_faithful_L2k | e9f7a0a | 48.9 [44,54] | 23.9 [20,28] | 9.4 [7,12] | 6.6 [5,9] | 2.2 [1,4] | 1.4 [1,2] | 0 |
| q08_hmt_v22_L2k | 5f97261 | 97.6 [97,98] | 92.5 [90,94] | 91.0 [89,93] | 86.9 [84,89] | 76.7 [74,80] | 80.1 [78,83] | 0 |
| q08_hmt_v22_lite | 5f97261 | 96.6 [96,98] | 83.1 [80,86] | 84.2 [82,86] | 76.9 [75,79] | 64.1 [61,67] | 74.5 [72,77] | 0 |
| q08_swa2k_ft | 91732d0 | 57.0 [54,60] | 40.2 [37,43] | 29.2 [27,32] | 22.2 [20,24] | 15.1 [14,16] | 13.8 [13,15] | 0 |
| q08_swa8k_ft | 5f97261 | 94.0 [92,96] | 90.5 [88,93] | 44.1 [40,49] | 24.9 [21,29] | 10.2 [8,13] | 5.8 [4,8] | 0 |

### Paired differences (HMT - baseline, same test items, 95% bootstrap CI)

| pair | 4K | 8K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|---|
| q08_hmt_faithful_L2k - q08_base_ft_full | -48.9 [-53,-44] | -73.4 [-77,-70] | -86.9 [-90,-84] | -87.5 [-90,-85] | -90.2 [-92,-88] | -91.0 [-93,-89] |
| q08_hmt_faithful_L2k - q08_base_ft_swa16k | -49.1 [-53,-44] | -73.2 [-77,-69] | -86.9 [-90,-84] | -42.2 [-47,-38] | -21.5 [-25,-18] | -8.4 [-11,-6] |
| q08_hmt_faithful_L2k - q08_swa2k_ft | -8.1 [-12,-4] | -16.2 [-19,-13] | -19.9 [-22,-17] † | -15.6 [-18,-13] † | -12.9 [-14,-12] † | -12.4 [-13,-12] † |
| q08_hmt_faithful_L2k - q08_swa8k_ft | -45.1 [-50,-40] | -66.6 [-71,-62] | -34.7 [-39,-30] | -18.2 [-22,-15] | -8.1 [-11,-6] | -4.4 [-6,-3] |
| q08_hmt_v22_L2k - q08_base_ft_full | -0.2 [-1,+1] | -4.9 [-7,-3] | -5.3 [-7,-3] | -7.2 [-10,-4] | -15.7 [-19,-13] | -12.4 [-15,-9] |
| q08_hmt_v22_L2k - q08_base_ft_swa16k | -0.5 [-2,+1] | -4.7 [-7,-3] | -5.3 [-7,-3] | +38.0 [+33,+43] | +53.0 [+48,+58] | +70.2 [+67,+74] |
| q08_hmt_v22_L2k - q08_swa2k_ft | +40.6 [+37,+44] † | +52.3 [+49,+56] † | +61.8 [+59,+65] † | +64.7 [+61,+68] † | +61.6 [+59,+65] † | +66.2 [+64,+69] † |
| q08_hmt_v22_L2k - q08_swa8k_ft | +3.6 [+2,+6] | +2.0 [-1,+5] | +46.9 [+42,+52] | +62.0 [+57,+66] | +66.4 [+63,+70] † | +74.2 [+71,+77] † |
| q08_hmt_v22_lite - q08_base_ft_full | -1.2 [-3,+0] | -14.2 [-17,-11] | -12.1 [-14,-10] | -17.2 [-20,-15] | -28.3 [-32,-25] | -17.9 [-21,-15] |
| q08_hmt_v22_lite - q08_base_ft_swa16k | -1.4 [-3,-0] | -14.1 [-17,-11] | -12.1 [-14,-10] | +28.0 [+23,+33] | +40.4 [+36,+45] | +64.6 [+61,+68] |
| q08_hmt_v22_lite - q08_swa2k_ft | +39.6 [+36,+43] † | +42.9 [+39,+46] † | +54.9 [+52,+58] † | +54.7 [+52,+58] † | +49.0 [+46,+52] † | +60.7 [+58,+63] † |
| q08_hmt_v22_lite - q08_swa8k_ft | +2.6 [+0,+5] | -7.4 [-11,-4] | +40.1 [+35,+45] | +52.0 [+48,+56] | +53.8 [+50,+58] | +68.7 [+66,+72] † |

Persistent inference state, HMT / baseline (MB; measured at the nearest benchmarked length >= L, the 4K column uses the 8K measurement). † in the table above = the baseline holds >2% less state than HMT at that length.

| pair | 4K | 8K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|---|
| q08_hmt_faithful_L2k / q08_base_ft_swa16k | 45 / 120 | 45 / 120 | 46 / 221 | 46 / 221 | 46 / 221 | 46 / 221 |
| q08_hmt_faithful_L2k / q08_swa2k_ft | 45 / 45 | 45 / 45 | 46 / 45 | 46 / 45 | 46 / 45 | 46 / 45 |
| q08_hmt_faithful_L2k / q08_swa8k_ft | 45 / 120 | 45 / 120 | 46 / 120 | 46 / 120 | 46 / 120 | 46 / 120 |
| q08_hmt_v22_L2k / q08_base_ft_swa16k | 85 / 120 | 85 / 120 | 100 / 221 | 110 / 221 | 136 / 221 | 185 / 221 |
| q08_hmt_v22_L2k / q08_swa2k_ft | 85 / 45 | 85 / 45 | 100 / 45 | 110 / 45 | 136 / 45 | 185 / 45 |
| q08_hmt_v22_L2k / q08_swa8k_ft | 85 / 120 | 85 / 120 | 100 / 120 | 110 / 120 | 136 / 120 | 185 / 120 |
| q08_hmt_v22_lite / q08_base_ft_swa16k | 80 / 120 | 80 / 120 | 84 / 221 | 89 / 221 | 104 / 221 | 127 / 221 |
| q08_hmt_v22_lite / q08_swa2k_ft | 80 / 45 | 80 / 45 | 84 / 45 | 89 / 45 | 104 / 45 | 127 / 45 |
| q08_hmt_v22_lite / q08_swa8k_ft | 80 / 120 | 80 / 120 | 84 / 120 | 89 / 120 | 104 / 120 | 127 / 120 |

### backbone: q4b
## RULER NIAH `test` split (25 samples/task, avg of 8 tasks, 95% CI)

| model | git | 4K | 16K | 64K | 128K | OOM |
|---|---|---|---|---|---|---|
| q4b_base_ft | a1f60d9 | 99.9 [100,100] | 99.1 [98,100] | 99.0 [98,100] | 98.5 [98,99] | 0 |
| q4b_hmt_v22 | 3ba71f7 | 99.1 [98,100] | 98.5 [97,100] | 97.1 [95,98] | 92.5 [89,95] | 0 |
| q4b_hmt_v24 (post-hoc) | bf0eefe | 99.2 [99,100] | 95.2 [94,97] | 76.4 [72,80] | 75.8 [72,80] | 0 |
| q4b_swa6k_ft | d8d88fc | 99.0 [98,100] | 38.6 [33,45] | 7.5 [4,11] | 4.5 [2,7] | 0 |
| q4b_swa8k_ft | 3ba71f7 | 99.1 [98,100] | 50.6 [44,57] | 10.6 [7,14] | 5.0 [2,8] | 0 |

### Paired differences (HMT - baseline, same test items, 95% bootstrap CI)

| pair | 4K | 16K | 64K | 128K |
|---|---|---|---|---|
| q4b_hmt_v22 - q4b_base_ft | -0.8 [-1,-0] | -0.6 [-2,+1] | -1.9 [-4,-0] | -6.0 [-9,-3] |
| q4b_hmt_v22 - q4b_swa6k_ft | +0.1 [-1,+1] | +59.9 [+54,+66] | +89.6 [+86,+93] | +88.0 [+84,+92] |
| q4b_hmt_v22 - q4b_swa8k_ft | +0.0 [-1,+1] | +47.9 [+42,+54] | +86.5 [+82,+90] | +87.5 [+83,+92] |
| q4b_hmt_v24 (post-hoc) - q4b_base_ft | -0.6 [-1,-0] | -3.9 [-6,-2] | -22.6 [-27,-19] | -22.8 [-26,-19] |
| q4b_hmt_v24 (post-hoc) - q4b_swa6k_ft | +0.2 [-0,+1] | +56.6 [+50,+63] | +68.9 [+63,+74] † | +71.2 [+66,+76] † |
| q4b_hmt_v24 (post-hoc) - q4b_swa8k_ft | +0.1 [-1,+1] | +44.6 [+38,+51] | +65.8 [+60,+71] | +70.8 [+66,+76] |

Persistent inference state, HMT / baseline (MB; measured at the nearest benchmarked length >= L, the 4K column uses the 8K measurement). † in the table above = the baseline holds >2% less state than HMT at that length.

| pair | 4K | 16K | 64K | 128K |
|---|---|---|---|---|
| q4b_hmt_v22 / q4b_swa6k_ft | 238 / 253 | 241 / 253 | 254 / 253 | 258 / 253 |
| q4b_hmt_v22 / q4b_swa8k_ft | 238 / 320 | 241 / 320 | 254 / 320 | 258 / 320 |
| q4b_hmt_v24 (post-hoc) / q4b_swa6k_ft | 255 / 253 | 252 / 253 | 264 / 253 | 275 / 253 |
| q4b_hmt_v24 (post-hoc) / q4b_swa8k_ft | 255 / 320 | 252 / 320 | 264 / 320 | 275 / 320 |

### backbone: gdn
## RULER NIAH `test2` split (50 samples/task, avg of 8 tasks, 95% CI)

| model | git | 4K | 8K | 16K | 32K | 64K | 128K | OOM |
|---|---|---|---|---|---|---|---|---|
| gdn_base_ft | 3ba71f7 | 59.5 [57,62] | 45.7 [43,48] | 33.1 [30,36] | 19.6 [18,22] | 17.2 [15,19] | 11.5 [10,13] | 0 |
| gdn_hmt_v22 | 3ba71f7 | 56.8 [54,59] | 53.7 [51,56] | 52.8 [50,55] | 45.5 [43,48] | 52.4 [50,55] | 50.4 [48,53] | 0 |

### Paired differences (HMT - baseline, same test items, 95% bootstrap CI)

| pair | 4K | 8K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|---|
| gdn_hmt_v22 - gdn_base_ft | -2.8 [-5,-1] † | +8.0 [+5,+11] † | +19.7 [+16,+23] † | +25.9 [+22,+29] † | +35.2 [+32,+38] † | +38.9 [+36,+42] † |

Persistent inference state, HMT / baseline (MB; measured at the nearest benchmarked length >= L, the 4K column uses the 8K measurement). † in the table above = the baseline holds >2% less state than HMT at that length.

| pair | 4K | 8K | 16K | 32K | 64K | 128K |
|---|---|---|---|---|---|---|
| gdn_hmt_v22 / gdn_base_ft | 155 / 52 | 155 / 52 | 157 / 52 | 161 / 52 | 170 / 52 | 187 / 52 |

## LongBench (English, 16 tasks; contaminated items excluded)

| model | single-doc QA | multi-doc QA | summarization | few-shot | synthetic | code | avg |
|---|---|---|---|---|---|---|---|
| q08_base_ft_full | 25.85 | 20.56 | 23.27 | 59.63 | 2.25 | 36.64 | 29.11 |
| q08_hmt_faithful_L2k | 15.99 | 12.81 | 19.72 | 52.17 | 4.25 | 36.97 | 24.03 |
| q08_hmt_v22_L2k | 25.46 | 25.35 | 23.21 | 59.17 | 5.00 | 31.38 | 29.52 |
| q08_hmt_v22_lite | 25.38 | 22.62 | 22.94 | 59.35 | 4.75 | 31.59 | 28.97 |
| q08_swa2k_ft | 16.08 | 15.03 | 19.49 | 50.52 | 1.75 | 35.45 | 23.61 |
| q08_swa8k_ft | 21.49 | 19.83 | 22.82 | 59.35 | 3.75 | 35.70 | 28.09 |
| q4b_base_ft | 45.41 | 45.99 | 28.75 | 69.78 | 57.00 | 64.05 | 50.74 |
| q4b_hmt_v22 | 41.47 | 45.45 | 27.90 | 69.43 | 23.75 | 62.10 | 45.28 |
| q4b_hmt_v24 (post-hoc) | 39.82 | 39.66 | 27.76 | 67.78 | 18.75 | 51.11 | 41.55 |
| q4b_swa6k_ft | 37.67 | 43.01 | 26.52 | 67.47 | 28.50 | 65.55 | 44.51 |
| q4b_swa8k_ft | 38.55 | 45.03 | 27.13 | 70.17 | 36.25 | 66.75 | 46.79 |

Paired difference of the task average (same items, 95% bootstrap CI):

* q08_hmt_faithful_L2k - q08_base_ft_full: -5.08 [-6.05, -4.15]
* q08_hmt_faithful_L2k - q08_swa2k_ft: +0.42 [-0.30, +1.13]
* q08_hmt_faithful_L2k - q08_swa8k_ft: -4.06 [-4.93, -3.23]
* q08_hmt_v22_L2k - q08_base_ft_full: +0.42 [-0.43, +1.24]
* q08_hmt_v22_L2k - q08_swa2k_ft: +5.91 [+5.01, +6.80]
* q08_hmt_v22_L2k - q08_swa8k_ft: +1.44 [+0.59, +2.31]
* q08_hmt_v22_lite - q08_base_ft_full: -0.13 [-0.94, +0.77]
* q08_hmt_v22_lite - q08_swa2k_ft: +5.36 [+4.51, +6.19]
* q08_hmt_v22_lite - q08_swa8k_ft: +0.88 [+0.10, +1.79]
* q4b_hmt_v22 - q4b_base_ft: -5.47 [-6.41, -4.49]
* q4b_hmt_v22 - q4b_swa6k_ft: +0.77 [-0.36, +1.87]
* q4b_hmt_v22 - q4b_swa8k_ft: -1.51 [-2.59, -0.45]
* q4b_hmt_v24 (post-hoc) - q4b_base_ft: -9.19 [-10.08, -8.15]
* q4b_hmt_v24 (post-hoc) - q4b_swa6k_ft: -2.96 [-3.90, -1.90]
* q4b_hmt_v24 (post-hoc) - q4b_swa8k_ft: -5.24 [-6.29, -4.19]
* q4b_hmt_v24 (post-hoc) - q4b_hmt_v22: -3.73 [-4.69, -2.82]
## LongBench-E fresh test split e_test (12 tasks, 881 items: 25 per task per length bucket, except qasper with 56 items, 6 of them >=8K; items not in LongBench v1, screened against LongAlign)

| model | single-doc QA | multi-doc QA | summarization | few-shot | synthetic | code | avg | 0-4k words | 4-8k words | 8-infk words |
|---|---|---|---|---|---|---|---|---|---|---|
| q08_base_ft_full | 15.70 | 24.71 | 23.37 | 52.97 | 3.33 | 34.85 | 28.93 | 27.48 | 30.23 | 28.27 |
| q08_hmt_v22_L2k | 19.12 | 27.25 | 23.62 | 53.63 | 6.67 | 30.52 | 29.68 | 28.56 | 29.63 | 29.77 |
| q08_hmt_v22_lite | 17.41 | 24.70 | 23.49 | 54.14 | 6.67 | 29.64 | 29.07 | 28.23 | 30.10 | 28.22 |
| q08_swa8k_ft | 16.02 | 23.58 | 24.33 | 56.66 | 5.33 | 33.20 | 29.91 | 29.94 | 30.79 | 28.18 |
| q4b_base_ft | 51.63 | 53.80 | 29.66 | 68.26 | 64.67 | 60.04 | 56.06 | 58.03 | 53.97 | 56.39 |
| q4b_hmt_v22 | 47.89 | 51.97 | 29.23 | 67.47 | 40.00 | 59.15 | 50.92 | 55.40 | 48.40 | 48.32 |
| q4b_hmt_v24 (post-hoc) | 49.25 | 51.01 | 28.96 | 65.10 | 38.66 | 51.38 | 48.71 | 52.22 | 46.16 | 47.92 |
| q4b_swa6k_ft | 48.86 | 49.02 | 27.44 | 63.44 | 50.67 | 65.00 | 51.95 | 56.37 | 51.88 | 47.29 |
| q4b_swa8k_ft | 48.49 | 53.36 | 28.70 | 66.44 | 58.66 | 65.83 | 55.08 | 59.33 | 53.70 | 51.84 |

Paired difference of the task average (same items, 95% bootstrap CI); overall, then per length bucket <4K / 4-8K / >=8K words:

* q08_hmt_v22_L2k - q08_base_ft_full: +0.75 [-0.90, +2.26] | +1.08 [-1.80, +3.94] / -0.60 [-3.52, +2.37] / +1.49 [-1.40, +4.42]
* q08_hmt_v22_L2k - q08_swa8k_ft: -0.23 [-2.01, +1.41] | -1.39 [-3.94, +1.42] / -1.16 [-3.92, +1.95] / +1.59 [-1.30, +4.56]
* q08_hmt_v22_lite - q08_base_ft_full: +0.14 [-1.57, +1.79] | +0.75 [-1.90, +3.47] / -0.13 [-3.10, +2.53] / -0.05 [-3.30, +3.22]
* q08_hmt_v22_lite - q08_swa8k_ft: -0.84 [-2.63, +0.78] | -1.72 [-4.19, +0.84] / -0.69 [-3.56, +2.26] / +0.04 [-3.17, +3.04]
* q4b_hmt_v22 - q4b_base_ft: -5.15 [-7.03, -3.33] | -2.63 [-5.78, +0.55] / -5.57 [-8.94, -2.22] / -8.06 [-12.29, -4.18]
* q4b_hmt_v22 - q4b_swa6k_ft: -1.04 [-3.26, +1.07] | -0.97 [-4.27, +2.57] / -3.48 [-7.15, -0.07] / +1.03 [-4.10, +5.79]
* q4b_hmt_v22 - q4b_swa8k_ft: -4.16 [-6.14, -2.09] | -3.93 [-6.95, -0.69] / -5.30 [-8.88, -1.75] / -3.52 [-8.97, +1.37]
* q4b_hmt_v24 (post-hoc) - q4b_base_ft: -7.35 [-9.12, -5.38] | -5.81 [-8.78, -2.97] / -7.81 [-11.01, -4.86] / -8.47 [-12.08, -5.22]
* q4b_hmt_v24 (post-hoc) - q4b_swa6k_ft: -3.24 [-5.09, -1.27] | -4.14 [-7.16, -1.17] / -5.72 [-9.12, -2.35] / +0.63 [-3.27, +4.05]
* q4b_hmt_v24 (post-hoc) - q4b_swa8k_ft: -6.36 [-8.33, -4.35] | -7.11 [-9.94, -4.06] / -7.53 [-10.95, -3.93] / -3.92 [-7.85, -0.04]
* q4b_hmt_v24 (post-hoc) - q4b_hmt_v22: -2.20 [-3.84, -0.30] | -3.18 [-6.36, +0.00] / -2.24 [-5.10, +0.67] / -0.40 [-4.35, +3.75]
## LongBench-E confirmation split e_confirm (10 tasks x 3 buckets x 20 = 600 fresh dev-pool items sharing no item, document or question with dev_small / e_test; pre-registered for the post-hoc v2.4 before any v2.4 result)

| model | single-doc QA | multi-doc QA | summarization | few-shot | synthetic | code | avg | 0-4k words | 4-8k words | 8-infk words |
|---|---|---|---|---|---|---|---|---|---|---|
| q4b_hmt_v22 | — | 55.72 | 28.45 | 57.87 | 41.66 | 56.20 | 47.98 | 51.21 | 46.93 | 45.80 |
| q4b_hmt_v24 (post-hoc) | — | 45.20 | 28.45 | 52.98 | 37.50 | 52.23 | 43.27 | 49.47 | 42.81 | 37.53 |
| q4b_swa6k_ft | — | 48.70 | 26.91 | 57.21 | 45.84 | 61.79 | 48.09 | 52.52 | 48.69 | 43.05 |
| q4b_swa8k_ft | — | 49.23 | 28.09 | 56.86 | 47.50 | 62.51 | 48.84 | 53.30 | 48.20 | 45.01 |

Paired difference of the task average (same items, 95% bootstrap CI); overall, then per length bucket <4K / 4-8K / >=8K words:

* q4b_hmt_v22 - q4b_swa6k_ft: -0.10 [-2.60, +2.29] | -1.31 [-4.95, +2.11] / -1.75 [-6.34, +3.11] / +2.75 [-1.97, +8.09]
* q4b_hmt_v22 - q4b_swa8k_ft: -0.86 [-3.41, +1.79] | -2.09 [-6.05, +1.71] / -1.27 [-5.56, +2.65] / +0.79 [-3.98, +5.78]
* q4b_hmt_v24 (post-hoc) - q4b_swa6k_ft: -4.81 [-7.48, -2.46] | -3.05 [-6.91, +0.67] / -5.87 [-10.84, -1.03] / -5.52 [-10.06, -0.34]
* q4b_hmt_v24 (post-hoc) - q4b_swa8k_ft: -5.57 [-7.96, -3.07] | -3.83 [-7.48, -0.48] / -5.39 [-9.83, -1.03] / -7.48 [-11.80, -2.90]
* q4b_hmt_v24 (post-hoc) - q4b_hmt_v22: -4.71 [-7.01, -2.37] | -1.74 [-5.84, +2.36] / -4.12 [-8.45, -0.51] / -8.27 [-12.18, -4.87]

## Inference efficiency, Qwen3.5-0.8B (MI210, prefill + 32 decode tokens; state = memory held before decoding)

| model | 8K s / state GB / peak GB | 16K s / state GB / peak GB | 32K s / state GB / peak GB | 64K s / state GB / peak GB | 128K s / state GB / peak GB | 256K s / state GB / peak GB |
|---|---|---|---|---|---|---|
| full_attention | 1.5 / 0.12 / 0.68 | 1.9 / 0.22 / 0.96 | 2.9 / 0.42 / 1.70 | 6.6 / 0.83 / 3.18 | 18.0 / 1.63 / 6.13 | 57.5 / 3.24 / 12.03 |
| swa2k | 1.5 / 0.04 / 0.22 | 1.9 / 0.04 / 0.22 | 2.5 / 0.04 / 0.22 | 3.8 / 0.04 / 0.22 | 6.3 / 0.04 / 0.22 | 11.4 / 0.04 / 0.22 |
| swa8k | 1.5 / 0.12 / 0.68 | 1.9 / 0.12 / 0.80 | 2.7 / 0.12 / 0.80 | 4.4 / 0.12 / 0.80 | 7.7 / 0.12 / 0.80 | 14.2 / 0.12 / 0.80 |
| swa16k | 1.5 / 0.12 / 0.68 | 1.9 / 0.22 / 0.88 | 2.9 / 0.22 / 1.05 | 4.9 / 0.22 / 1.05 | 8.9 / 0.22 / 1.05 | 16.8 / 0.22 / 1.05 |
| hmt_faithful | 1.6 / 0.05 / 0.23 | 2.0 / 0.05 / 0.54 | 2.8 / 0.05 / 1.15 | 4.5 / 0.05 / 1.23 | 7.8 / 0.05 / 1.30 | 14.5 / 0.05 / 1.43 |
| hmt_v22 | 1.8 / 0.09 / 0.35 | 2.3 / 0.10 / 0.46 | 3.1 / 0.11 / 1.08 | 5.0 / 0.14 / 1.23 | 8.5 / 0.18 / 1.30 | 15.7 / 0.29 / 1.43 |
| hmt_v22_lite | 1.8 / 0.08 / 0.30 | 2.2 / 0.08 / 0.47 | 3.1 / 0.09 / 1.08 | 4.9 / 0.10 / 1.23 | 8.4 / 0.13 / 1.30 | 15.6 / 0.17 / 1.43 |

## Inference efficiency, Qwen3.5-4B (MI210, prefill + 32 decode tokens; state = memory held before decoding)

| model | 8K s / state GB / peak GB | 16K s / state GB / peak GB | 32K s / state GB / peak GB | 64K s / state GB / peak GB | 128K s / state GB / peak GB |
|---|---|---|---|---|---|
| swa8k | 2.5 / 0.32 / 1.26 | 3.7 / 0.32 / 1.57 | 6.0 / 0.32 / 1.57 | 10.7 / 0.32 / 1.57 | 20.1 / 0.32 / 1.57 |
| swa6k | 2.5 / 0.25 / 0.96 | 3.7 / 0.25 / 1.19 | 6.0 / 0.25 / 1.19 | 10.6 / 0.25 / 1.19 | 19.8 / 0.25 / 1.19 |
| hmt_v22 | 3.5 / 0.24 / 0.75 | 4.9 / 0.24 / 0.80 | 7.8 / 0.24 / 1.86 | 13.8 / 0.25 / 2.13 | 25.6 / 0.26 / 2.30 |
| full_attention | 2.4 / 0.32 / 1.26 | 3.7 / 0.59 / 1.71 | 7.1 / 1.13 / 2.91 | 16.9 / 2.20 / 5.32 | 47.3 / 4.35 / 10.15 |
| hmt_v24 | 3.2 / 0.26 / 0.84 | 4.6 / 0.25 / 0.89 | 7.6 / 0.27 / 1.59 | 13.2 / 0.26 / 3.71 | 24.8 / 0.28 / 4.24 |

## Inference efficiency, GDN-1.3B (MI210, prefill + 32 decode tokens; state = memory held before decoding)

| model | 8K s / state GB / peak GB | 16K s / state GB / peak GB | 32K s / state GB / peak GB | 64K s / state GB / peak GB | 128K s / state GB / peak GB | 256K s / state GB / peak GB |
|---|---|---|---|---|---|---|
| gdn | 1.8 / 0.05 / 0.60 | 2.1 / 0.05 / 0.63 | 2.7 / 0.05 / 0.63 | 3.6 / 0.05 / 0.63 | 5.8 / 0.05 / 0.63 | 10.5 / 0.05 / 0.63 |
| gdn_hmt_v22 | 2.3 / 0.15 / 0.47 | 2.8 / 0.16 / 0.54 | 3.9 / 0.16 / 1.27 | 5.9 / 0.17 / 1.45 | 10.3 / 0.19 / 1.58 | 18.4 / 0.22 / 1.85 |