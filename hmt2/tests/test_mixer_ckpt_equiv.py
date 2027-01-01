"""A/B in one process: HMT training step (fwd+bwd) with the nested token-mixer checkpoint off vs on
(hmt2.state.MIXER_CKPT). Same weights, same sample, same python RNG for episodic teacher forcing.
Reports loss, total grad norm, max |grad difference| relative to the grad norm, and peak memory of each run."""
import argparse, os, pickle, random, types
import torch
import hmt2.state as st
from hmt2.backbone import load_backbone
from hmt2.hmt import HMT, HMTConfig
from hmt2.train import forward_sample

p = argparse.ArgumentParser()
p.add_argument("--backbone", required=True); p.add_argument("--init_ckpt", default=None)
p.add_argument("--data", required=True); p.add_argument("--heads", required=True)
p.add_argument("--min_len", type=int, default=11500); p.add_argument("--max_len", type=int, default=12500)
a = p.parse_args()
torch.manual_seed(0)
cfg = HMTConfig(segment_len=2048, num_mem=8, num_sensory=32, mem_norm=True, recall_norm=True, query_full=True,
                episodic_topk=24, episodic_chunk=128, episodic_tf=0.5, episodic_loss=0.0, carry_state=True,
                carry_clean=True, episodic_neighbors=1, episodic_merge=True, episodic_attn=24,
                episodic_attn_int8=True, episodic_attn_heads=a.heads)
cfg.min_first_seg = max(cfg.min_first_seg, cfg.episodic_chunk)
bb = load_backbone(a.backbone, dtype=torch.float32, gradient_checkpointing=True)
m = HMT(bb, cfg)
if a.init_ckpt:
    sd = torch.load(os.path.join(a.init_ckpt, "model.pt"), map_location="cpu", weights_only=True)
    m.load_state_dict({("bb." + k if not k.startswith("bb.") else k): v for k, v in sd.items()}, strict=False)
m = m.cuda().train(); m.summary_mb = 4
tr = pickle.load(open(os.path.join(a.data, "train.pkl"), "rb"))
s = next(x for x in tr if x["type"] == "synth" and a.min_len <= len(x["ids"]) <= a.max_len)


def step(flag):
    st.MIXER_CKPT = flag
    m.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    random.seed(1); torch.manual_seed(1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = forward_sample(m, s, types.SimpleNamespace(mode="hmt"), cfg, "cuda")
    loss = out["loss"].item()
    out["loss"].backward(); torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 2**30
    g = {n: p.grad.detach().float().cpu() for n, p in m.named_parameters() if p.grad is not None}
    del out
    return loss, g, peak


res = {}
for flag in (False, True):
    res[flag] = step(flag)
(l0, g0, p0), (l1, g1, p1) = res[False], res[True]
n0 = sum(v.norm() ** 2 for v in g0.values()) ** 0.5
n1 = sum(v.norm() ** 2 for v in g1.values()) ** 0.5
assert g0.keys() == g1.keys(), "different set of parameters received gradients"
dmax = max((g0[k] - g1[k]).abs().max().item() for k in g0)
rel = [((g0[k] - g1[k]).norm() / (g0[k].norm() + 1e-12)).item() for k in g0]
print(f"RESULT len={len(s['ids'])} loss off={l0:.6f} on={l1:.6f} | gradnorm off={n0:.6f} on={n1:.6f} | "
      f"params with grad {len(g0)} | max|dg|={dmax:.3e} max per-param rel={max(rel):.3e} | "
      f"peak off={p0:.2f} GiB on={p1:.2f} GiB", flush=True)
