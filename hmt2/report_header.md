## Scope of the claims

All numbers below are paired differences on the same held-out items, with 95% bootstrap CIs, taken from the tables
further down. "Memory-matched" means equal persistent inference state. The pre-registered HMT model is **v2.2** at
every size.

**Where HMT is better: RULER NIAH beyond the attention window**
- **Qwen3.5-4B vs SWA-6K** (state within 2%):
  - 4K: +0.1
  - 16K / 64K / 128K: +59.9 / +89.6 / +88.0
- **Qwen3.5-0.8B, memory-capped v2.2-lite vs SWA-8K:**
  - up to 64K, where lite holds at most SWA-8K's state: +40.1 / +52.0 / +53.8 at 16K / 32K / 64K
  - 128K, where lite holds 6% more state: +68.7
- **SSMs vs the same SSM fine-tuned on the same data and steps:**
  - 128K gains: +35.6 (GDN), +24.1 (KDA), +22.6 (GKA)
  - significant from 16K on for all three; at 8K significant for KDA and GKA, marginal for GDN (+2.8 [+0.3, +5.4])
  - GDN loses at 4K: -2.9 [-5, -1]

**Where HMT ties memory-matched SWA: LongBench (natural tasks)**
- **4B, v2.2 vs SWA-6K:**
  - LongBench v1: +0.77 [-0.36, +1.87]
  - LongBench-E e_test: -1.04 [-3.26, +1.07], including a significant loss in the 4-8K bucket, -3.48 [-7.15, -0.07]
  - fresh e_confirm: -0.10 [-2.60, +2.29]
- **0.8B, v2.2 vs SWA-8K:**
  - LongBench v1: +1.44 [+0.59, +2.31]
  - LongBench-E e_test: -0.23 [-2.01, +1.41], so the v1 win did not replicate

**Where HMT loses**
- **4B vs SWA-8K (25% more state):**
  - LongBench v1: -1.51 [-2.59, -0.45]
  - e_test: -4.16 [-6.14, -2.09]
  - e_confirm: -0.86 [-3.41, +1.79], not significant
- **vs full attention** (not a target of this study; reported for reference):
  - 4B: LongBench v1 -5.47, e_test -5.15, RULER at 128K -6.0
  - 0.8B: RULER at 128K -12.4; LongBench ties (v1 +0.42, e_test +0.75)

**The post-hoc v2.4 failed and was not adopted.** v2.4 used a 4K local segment and 8 re-read chunks. It was chosen on
dev_small, using an inference-only proxy on the v2.2 checkpoint. Trained from scratch, it lost its pre-registered
acceptance test on e_confirm:
- vs SWA-6K: -4.81 [-7.48, -2.46]
- vs v2.2: -4.71 [-7.01, -2.37]

It was also worse than v2.2 on e_test (-2.20), LongBench v1 (-3.73) and RULER at 128K (75.8 vs 92.5).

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
    state. The only larger-state comparator there is SWA-16K (220 MB), which is a test-time window on the
    full-attention checkpoint, not a trained SWA model. The pre-registered memory-capped v2.2-lite holds at most
    SWA-8K's state up to 64K, and 6% more at 128K.
  - 4B: SWA-6K (253 MB) is within 2% of HMT v2.2 (228-258 MB).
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
  - The e_confirm split removes every such overlap by construction.
- **Post-hoc variant:** `q4b_hmt_v24 (post-hoc)` (4K local segment, 8 re-read chunks, same 5,120-token attention
  budget as v2.2) was designed after v2.2's per-task e_test losses had been seen, and selected on dev_small. Its
  e_test, LongBench v1 and RULER numbers are a second look at those splits. Its acceptance test is e_confirm,
  pre-registered before any v2.4 result. The pre-registered headline model stays `q4b_hmt_v22`.
