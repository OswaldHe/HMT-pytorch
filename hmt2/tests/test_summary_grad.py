"""summary_grad=False: identical forward (loss, recall logits), recall projections still trained, backward cheaper.
GPU test (Qwen3.5-0.8B, v2.2-style config, real 16K training samples)."""
import random
import time
import pickle

import torch

from hmt2.backbone import load_backbone
from hmt2.hmt import HMT, HMTConfig
from hmt2.train import prep_sample

tr = pickle.load(open("/home/oswaldhe/hmt_work/data/train/Qwen__Qwen3.5-0.8B-Base_L16384/train.pkl", "rb"))
samples = sorted(tr[200:260], key=lambda s: -len(s["ids"]))[:4]
bb = load_backbone("Qwen/Qwen3.5-0.8B-Base", dtype=torch.float32, gradient_checkpointing=True).cuda()
base = dict(segment_len=2048, num_mem=8, num_sensory=32, mem_norm=True, recall_norm=True, query_full=True,
            carry_state=True, carry_clean=True, episodic_topk=24, episodic_neighbors=1, episodic_merge=True,
            episodic_loss=0.0, episodic_tf=0.5)
torch.manual_seed(0)
m = HMT(bb, HMTConfig(**base)).cuda().train()
preps = [prep_sample(s, None, m.cfg, "cuda") for s in samples]
res = {}
for sg in (True, False):
    m.cfg.summary_grad = sg
    m.zero_grad(set_to_none=True)
    losses = []
    torch.cuda.synchronize(); t = time.time()
    for d in preps:
        random.seed(1)  # episodic teacher forcing draws
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(samples=[d])
        losses.append(float(out["loss"]))
        out["loss"].backward()
    torch.cuda.synchronize()
    g = {n: (p.grad.norm().item() if p.grad is not None else 0.0) for n, p in m.named_parameters()
         if n.startswith(("wq", "wk", "mem_init", "mem_scale", "recall_logit_scale", "sum_prompt"))}
    bbg = sum(p.grad.norm().item() ** 2 for n, p in m.named_parameters() if n.startswith("bb.") and p.grad is not None) ** .5
    res[sg] = (losses, g, bbg, time.time() - t)
    print(f"summary_grad={sg}: {res[sg][3]:.1f}s losses {[round(x, 5) for x in losses]} grads {g} |bb grad| {bbg:.4f}",
          flush=True)
dl = max(abs(a - b) for a, b in zip(res[True][0], res[False][0]))
print("max |loss diff|", dl)
assert dl < 1e-3, "forward must be identical (up to kernel nondeterminism)"
assert res[False][1]["wq.weight"] > 0 and res[False][1]["wk.weight"] > 0, "recall projections must still train"
assert res[False][1].get("sum_prompt", 0) == 0.0, "summary prompt gets no gradient without the summary graph"
print(f"OK: same forward (max diff {dl:.2e}); time {res[True][3]:.1f}s -> {res[False][3]:.1f}s")
