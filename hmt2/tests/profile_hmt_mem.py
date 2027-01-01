"""Where does HMT training memory go?  One forward+backward of one training sample with CUDA allocation history,
replayed to find the peak and the live allocations at that moment, grouped by the innermost hmt2/ source line
(and by the innermost library frame).

python -m hmt2.tests.profile_hmt_mem --backbone <name|path> [--init_ckpt DIR] --heads 5:12 --min_len 8000 --max_len 9000
"""
from __future__ import annotations

import argparse
import collections
import os
import pickle
import types

import torch

from hmt2.backbone import load_backbone
from hmt2.hmt import HMT, HMTConfig
from hmt2.train import forward_sample

p = argparse.ArgumentParser()
p.add_argument("--backbone", required=True)
p.add_argument("--init_ckpt", default=None)
p.add_argument("--data", required=True)
p.add_argument("--heads", required=True)
p.add_argument("--attn_layers", type=int, default=24)
p.add_argument("--min_len", type=int, default=8000)
p.add_argument("--max_len", type=int, default=9000)
p.add_argument("--type", default="synth")
p.add_argument("--summary_mb", type=int, default=4)
a = p.parse_args()

cfg = HMTConfig(segment_len=2048, num_mem=8, num_sensory=32, mem_norm=True, recall_norm=True, query_full=True,
                episodic_topk=24, episodic_chunk=128, episodic_tf=0.5, episodic_loss=0.0, carry_state=True,
                carry_clean=True, episodic_neighbors=1, episodic_merge=True, episodic_attn=a.attn_layers,
                episodic_attn_int8=True, episodic_attn_heads=a.heads)
cfg.min_first_seg = max(cfg.min_first_seg, cfg.episodic_chunk)
bb = load_backbone(a.backbone, dtype=torch.float32, gradient_checkpointing=True)
model = HMT(bb, cfg)
if a.init_ckpt:
    sd = torch.load(os.path.join(a.init_ckpt, "model.pt"), map_location="cpu", weights_only=True)
    if not any(k.startswith("bb.") for k in sd):
        sd = {"bb." + k: v for k, v in sd.items()}
    print("init", [len(x) for x in model.load_state_dict(sd, strict=False)])
model = model.cuda().train()
model.summary_mb = a.summary_mb
train = pickle.load(open(os.path.join(a.data, "train.pkl"), "rb"))
s = next(x for x in train if x["type"] == a.type and a.min_len <= len(x["ids"]) <= a.max_len)
print(f"sample type={s['type']} len={len(s['ids'])}", flush=True)
args = types.SimpleNamespace(mode="hmt")

w = torch.cuda.memory_allocated()
# warm-up step (kernel autotuning allocations), then the measured step
for it in range(2):
    model.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    if it == 1:
        torch.cuda.memory._record_memory_history(max_entries=400000, stacks="python")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = forward_sample(model, s, args, cfg, "cuda")
    f_peak = torch.cuda.max_memory_allocated()
    out["loss"].backward()
    torch.cuda.synchronize()
    print(f"iter {it}: weights {w / 2**30:.2f} GiB | fwd peak {f_peak / 2**30:.2f} | fwd+bwd peak "
          f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
snap = torch.cuda.memory._snapshot()
torch.cuda.memory._record_memory_history(enabled=None)

# replay the trace
live, cur, peak, peak_live = {}, 0, 0, {}
for e in snap["device_traces"][0]:
    act = e["action"]
    if act == "alloc":
        live[e["addr"]] = e
        cur += e["size"]
        if cur > peak:
            peak, peak_live = cur, dict(live)
    elif act in ("free_completed",):
        if e["addr"] in live:
            cur -= live.pop(e["addr"])["size"]
print(f"trace peak (above pre-trace live memory): {peak / 2**30:.2f} GiB, {len(peak_live)} live allocations")


def key(frames, pred):
    for f in frames:
        if pred(f["filename"]):
            return f"{os.path.basename(f['filename'])}:{f['line']} {f['name']}"
    return "?"


for title, pred in [("innermost hmt2/ frame", lambda fn: "/hmt2/" in fn),
                    ("innermost library frame (fla/transformers/torch.utils)", lambda fn: any(
                        t in fn for t in ("/fla/", "/transformers/", "torch/utils/checkpoint", "torch/nn/functional")))]:
    agg = collections.Counter()
    cnt = collections.Counter()
    for e in peak_live.values():
        k = key(e.get("frames", []), pred)
        agg[k] += e["size"]
        cnt[k] += 1
    print(f"\n== live at peak, by {title} ==")
    for k, v in agg.most_common(25):
        print(f"{v / 2**30:7.2f} GiB  n={cnt[k]:5d}  {k}")
