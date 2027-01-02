## Scope of the claims

All numbers below are paired differences on the same held-out items, with 95% bootstrap CIs, taken from the tables
further down. "Memory-matched" means equal persistent inference state. The pre-registered HMT model is **v2.2** at
every size. **v2.2-lite** is the same 0.8B v2.2 checkpoint run with a pre-registered test-time cap: 2 probe heads and
12 re-read chunks.

**Where HMT is better: RULER NIAH beyond the attention window**
- **Qwen3.5-4B, v2.2 vs SWA-6K** (SWA-6K 253 MB; v2.2 measured 191-226 MB under state definition v3, 238-258 under
  v2 -- content-dependent, see Disclosures; analytic worst case 226-251 MB, i.e. matched, not smaller):
  - 16K / 64K / 128K: +59.9 / +89.6 / +88.0
  - 4K: tie, +0.1 [-1, +1]
- **Qwen3.5-0.8B vs SWA-8K** (120 MB):
  - v2.2 at 16K / 32K, where it holds less state (88 / 101 MB, v3; 100 / 110 under v2): +46.9 / +62.0
  - v2.2-lite, up to 64K, holding at most SWA-8K's state: +40.1 / +52.0 / +53.8 at 16K / 32K / 64K
  - v2.2-lite at 128K: +68.7 (117 MB under v3, below SWA-8K's 120; 127 MB = 6% more under v2)
- **SSMs vs the same SSM fine-tuned on the same data and steps:**
  - 128K gains: +35.6 (GDN), +24.1 (KDA), +22.6 (GKA)
  - significant from 16K on for all three; at 8K significant for KDA and GKA, marginal for GDN (+2.8 [+0.3, +5.4])
  - at 4K: GDN loses -2.9 [-5, -1]; KDA +0.8 and GKA +1.1 are ties
  - HMT adds state: GDN+HMT holds 113-143 MB at 8K-128K vs GDN's 52 MB, 2.2-2.8x (v3; 155-187 MB, 3.0-3.6x under
    v2). KDA and GKA state was not
    measured. The SSM comparison is "SSM with HMT vs the SSM itself", as the study defines it, not a
    memory-matched one.

**Where HMT ties or trails memory-matched SWA: LongBench (natural tasks)**
- **4B, v2.2 vs SWA-6K:**
  - LongBench v1: +0.77 [-0.36, +1.87]
  - LongBench-E e_test: -1.04 [-3.26, +1.07], including a significant loss in the 4-8K bucket, -3.48 [-7.15, -0.07]
  - fresh e_confirm: -0.10 [-2.60, +2.29]
  - fresh e_confirm2 (round 2): -2.47 [-5.43, +0.45], with 4-8K -7.69 [-13.36, -2.24]
  - the 4-8K loss is consistent; pooled over e_test + e_confirm + e_confirm2 (exploratory, 2020 items): all -1.15
    [-2.61, +0.32], <4K +0.52, 4-8K -4.15 [-6.78, -1.57], >=8K +0.07
- **0.8B, v2.2 vs SWA-8K:**
  - LongBench v1: +1.44 [+0.59, +2.31]
  - LongBench-E e_test: -0.23 [-2.01, +1.41], so the v1 win did not replicate

**Where HMT loses**
- **0.8B RULER at 8K** (inside SWA-8K's window): v2.2-lite vs SWA-8K -7.4 [-11, -4] (lite 80 vs 120 MB). v2.2
  vs SWA-8K is +2.0 [-1, +5], a tie.
- **4B vs SWA-8K** (320 MB, 42-68% more than v2.2's measured v3 state):
  - LongBench v1: -1.51 [-2.59, -0.45]
  - e_test: -4.16 [-6.14, -2.09]
  - e_confirm: -0.86 [-3.41, +1.79], not significant
  - e_confirm2: -5.56 [-8.47, -2.78]
- **vs full attention** (not a target of this study; reported for reference):
  - 4B: LongBench v1 -5.47, e_test -5.15; RULER -0.8 / -0.6 / -1.9 / -6.0 at 4K / 16K / 64K / 128K
  - 0.8B: RULER -4.9 to -15.7 at 8K-128K; LongBench ties (v1 +0.42, e_test +0.75)
- **Speed and peak memory vs SWA** (4B, MI210):
  - HMT v2.2 is 1.3-1.5x slower than SWA-6K (128K: 24.6 vs 19.2 s; 8K: 3.2 vs 2.2 s), and 1.9x faster than full
    attention at 128K (47.3 s).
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

**Round 2 (2027-01-02): an inference-setting candidate failed; training made 3x faster.** The candidate was the v2.2
checkpoint with a 4K segment and 8 re-read chunks (q4b_hmt_v22_L4k). It was selected on two dev splits (+2.4 / +2.9
over SWA-6K) and pre-registered (12791bc) with the fresh e_confirm2 as its acceptance test. Result vs SWA-6K: -2.43
[-4.91, -0.01], 'worse' under the pre-registered rule (the upper bound is on 0 within Monte Carlo error); RULER dev
fell at 64K (88.4 vs 98.1). Not adopted. Speed: the multi-GPU slowdown was traced to the allocator (3.0x, identical
losses), and an opt-in no-autograd summary pass cuts a 4B step by 19% (identical forward).

**Efficiency, 4B at 128K (MI210):**

| model | persistent state | prefill + decode time | peak memory |
|---|---|---|---|
| HMT v2.2 | 0.23 GB (v3; 0.26 under v2) | 24.6 s | 2.30 GB |
| full attention | 4.35 GB | 47.3 s (older run, see note) | 10.15 GB |
| SWA-6K | 0.25 GB | 19.2 s | 1.19 GB |

## Disclosures

- **Memory matching is on persistent inference state** (what is held between prefill and decoding), measured with
  `bench_efficiency.py`, not on transient prefill peak: HMT's peak is about 2x SWA-6K's at 4B / 128K (2.30 vs 1.19 GB).
  Under every paired RULER table, a state table gives HMT / baseline MB. A † marks cells where the baseline holds
  >2% less state than HMT.
  - 0.8B: HMT v2.2's wins over SWA-8K at 64K and 128K (136 and 185 MB vs 120 MB) are against an SWA with less
    state. The only larger-state comparator there is SWA-16K (221 MB), which is a test-time window on the
    full-attention checkpoint, not a trained SWA model. The pre-registered memory-capped v2.2-lite holds at most
    SWA-8K's state up to 64K, and 6% more at 128K.
  - 4B: SWA-6K (253 MB) vs HMT v2.2: 191-226 MB measured under v3 (238-258 under v2); v2.2's analytic worst case
    (24 unique re-read chunks) is 226-251 MB, so SWA-6K is matched to v2.2, not larger.
  - **State definition v3 (2027-01-02, post-hoc implementation fix):** the probe query pass's capture buffers
    (33.6 MB at 4B) were pinned by views until decoding; they are now freed (outputs unchanged). All arms were
    re-measured; v2 tables are kept as `*_statedef2.json`. The fix came right after a round-2 variant had been found
    not registrable under v2. HMT state is measured on random token ids and depends on how many selected chunks
    overlap (v2.2: 239 vs 253 MB at 32K in two runs), so the analytic worst case is the safer number. The full-
    attention 128K row (state deterministic) is copied from the v2 run after an OOM on a GPU with leaked memory;
    its latency comes from that older run, in which other arms were 3-10% slower.
- **SWA-6K (4B) was registered after the 4B LongBench v1 result** (HMT vs SWA-8K = -1.51) had been seen. The original
  SWA-8K match rested on estimates that measurement later contradicted. Both SWA sizes are reported.
- **Training:**
  - Every HMT / baseline pair uses the same data, steps, batch, learning rates and seed (checkpoint `meta.json`).
  - HMT additionally trains its new parameters (memory, recall and probe modules) at `hmt_lr` = 2e-4. That is
    10x the backbone lr at 0.8B and on the SSMs (full fine-tuning at 2e-5), and 2x the LoRA lr at 4B.
  - Training cost (4B LoRA, one GPU, same samples): HMT v2.2 1.63x SWA-6K per token (21.9 vs 13.4 s / step); 1.31x
    with the opt-in `summary_grad=false`. The earlier 2-2.6x came from multi-GPU runs slowed by
    `expandable_segments` + RCCL (GEMMs ~5x slower per call, all arms); the default allocator removes it (3.0x
    faster multi-GPU training, identical losses).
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
