## Scope of the claims

_Filled in when the last pre-registered results are in; see the tables below._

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
