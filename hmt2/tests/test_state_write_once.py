"""A/B in one process: HMT training step (fwd+bwd) under memory-only implementation switches.
Configs (--seq, comma separated): W = carried state written once (default code), R = old behaviour (a checkpoint
recompute rewrites the state dict). Same weights, same sample, same RNG for every run. --no_cast_cache disables
autocast's weight-cast cache. (A nested token-mixer checkpoint was also tried here: 0.59% gradient gap from bf16
accumulation order -- 2e-8 with the cast cache off -- and more memory than W; removed, see EXPERIMENTS.md.)
Reports loss, grad norm, relative gradient difference and peak memory for each compared pair."""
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
p.add_argument("--seq", default="W,R,W"); p.add_argument("--no_cast_cache", action="store_true")
p.add_argument("--cfg_from", default=None, help="meta.json of a training run: use its HMT config (hmt__* args)")
p.add_argument("--batch", type=int, default=0, help="N>0: train.py's path, model(samples=...) on N prepped samples")
a = p.parse_args()
torch.manual_seed(0)
cfg = HMTConfig(segment_len=2048, num_mem=8, num_sensory=32, mem_norm=True, recall_norm=True, query_full=True,
                episodic_topk=24, episodic_chunk=128, episodic_tf=0.5, episodic_loss=0.0, carry_state=True,
                carry_clean=True, episodic_neighbors=1, episodic_merge=True, episodic_attn=24,
                episodic_attn_int8=True, episodic_attn_heads=a.heads)
if a.cfg_from:
    import json
    from dataclasses import fields
    ma = json.load(open(a.cfg_from)); ma = ma.get("args", ma)
    cfg = HMTConfig(**{f.name: ma[f"hmt__{f.name}"] for f in fields(HMTConfig) if f"hmt__{f.name}" in ma})
cfg.min_first_seg = max(cfg.min_first_seg, cfg.episodic_chunk)
bb = load_backbone(a.backbone, dtype=torch.float32, gradient_checkpointing=True)
m = HMT(bb, cfg)
if a.init_ckpt:
    sd = torch.load(os.path.join(a.init_ckpt, "model.pt"), map_location="cpu", weights_only=True)
    m.load_state_dict({("bb." + k if not k.startswith("bb.") else k): v for k, v in sd.items()}, strict=False)
m = m.cuda().train(); m.summary_mb = 4
tr = pickle.load(open(os.path.join(a.data, "train.pkl"), "rb"))
pool = [x for x in tr if x["type"] == "synth" and a.min_len <= len(x["ids"]) <= a.max_len]
s = pool[0]
if a.batch:
    from hmt2.train import prep_sample, n_segments
    ns0 = None
    bsamples = []
    for x in pool:
        d = prep_sample(x, types.SimpleNamespace(), cfg, "cuda")
        if ns0 is None or n_segments(d, cfg) == ns0:
            ns0 = n_segments(d, cfg); bsamples.append(d)
        if len(bsamples) == a.batch:
            break
    print(f"batched path: {len(bsamples)} samples, {ns0} segments each, lens {[len(d['ids']) for d in bsamples]}")


def step(cfgname):
    st._WRITE_ONCE = cfgname != "R"
    m.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    random.seed(1); torch.manual_seed(1)
    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=not a.no_cast_cache):
        out = m(samples=bsamples) if a.batch else forward_sample(m, s, types.SimpleNamespace(mode="hmt"), cfg, "cuda")
    loss = out["loss"].item()
    out["loss"].backward(); torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 2**30
    g = {n: p.grad.detach().float().cpu() for n, p in m.named_parameters() if p.grad is not None}
    del out
    return loss, g, peak


def cmp(tag, A, B):
    (la, ga, pa), (lb, gb, pb) = A, B
    na = sum(v.norm() ** 2 for v in ga.values()) ** 0.5
    nb = sum(v.norm() ** 2 for v in gb.values()) ** 0.5
    assert ga.keys() == gb.keys(), "different set of parameters received gradients"
    dn = sum((ga[k] - gb[k]).norm() ** 2 for k in ga) ** 0.5
    rel = sorted(((((ga[k] - gb[k]).norm() / (ga[k].norm() + 1e-12)).item(), k) for k in ga), reverse=True)
    print(f"RESULT {tag} len={len(s['ids'])} loss {la:.6f} / {lb:.6f} | gradnorm {na:.6f} / {nb:.6f} | "
          f"|dg|/|g| total={(dn / na).item():.3e} | peak {pa:.2f} / {pb:.2f} GiB", flush=True)
    for r, k in rel[:4]:
        print(f"   top rel {r:.3e}  |g|={ga[k].norm().item():.3e}  {k}", flush=True)


seq = a.seq.split(",")
runs = []
for c in seq:
    runs.append(step(c))
    print(f"run {len(runs)} {c}: loss {runs[-1][0]:.6f} peak {runs[-1][2]:.2f} GiB"
          f"{' (no cast cache)' if a.no_cast_cache else ''}", flush=True)
for i in range(len(seq)):
    for j in range(i + 1, len(seq)):
        if seq[i] == seq[j] or "W" in (seq[i], seq[j]):
            cmp(f"{seq[i]}{i + 1}-vs-{seq[j]}{j + 1}", runs[i], runs[j])
