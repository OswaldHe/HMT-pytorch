"""A/B: HMT training step with and without copying carried fla states (HMT_NO_STATE_CLONE=1 disables the copy).
Prints loss, grad norms and peak memory; run twice in separate processes and compare."""
import argparse, os, pickle, random, types
import torch
from hmt2.backbone import load_backbone
from hmt2.hmt import HMT, HMTConfig
from hmt2.train import forward_sample

p = argparse.ArgumentParser()
p.add_argument("--backbone", required=True); p.add_argument("--init_ckpt", default=None)
p.add_argument("--data", required=True); p.add_argument("--heads", required=True)
p.add_argument("--min_len", type=int, default=11500); p.add_argument("--max_len", type=int, default=12500)
a = p.parse_args()
torch.manual_seed(0); random.seed(0)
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
torch.cuda.reset_peak_memory_stats()
random.seed(1)
with torch.autocast("cuda", dtype=torch.bfloat16):
    out = forward_sample(m, s, types.SimpleNamespace(mode="hmt"), cfg, "cuda")
out["loss"].backward(); torch.cuda.synchronize()
g = {n: p.grad.float().norm().item() for n, p in m.named_parameters() if p.grad is not None}
tot = sum(v * v for v in g.values()) ** 0.5
pick = [n for n in g if "mem_init" in n][:1] + [n for n in g if "layers.0." in n and "weight" in n][:1] + \
       [n for n in g if "layers.23." in n and "weight" in n][:1]
print(f"RESULT clone={'off' if os.environ.get('HMT_NO_STATE_CLONE') == '1' else 'on'} len={len(s['ids'])} "
      f"loss={out['loss'].item():.6f} gradnorm={tot:.6f} " + " ".join(f"{n.split('.')[-3] if n.count('.')>2 else n}={g[n]:.6f}" for n in pick)
      + f" peak={torch.cuda.max_memory_allocated() / 2**30:.2f}GiB", flush=True)
