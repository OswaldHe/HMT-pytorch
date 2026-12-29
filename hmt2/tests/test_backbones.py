"""SSM backbone checks (GPU): PG19 loss sanity, carry_state equivalence, ComplexKDA kernel parity, generation.

python -m hmt2.tests.test_backbones m-a-p/1.3B-100B-GatedDeltaNet-pure
"""
import os
import pickle
import sys
import time

import torch

from hmt2.backbone import load_backbone
from hmt2.hmt import shifted_lm_loss
from hmt2.state import StateCarrier

name = sys.argv[1]
bb = load_backbone(name, dtype=torch.bfloat16).cuda().eval()
print(name, bb.family, "prefix", bb.prefix_ids, "params", sum(p.numel() for p in bb.parameters()) / 1e6)
tag = name.replace("/", "__") + "_L16384"
val = pickle.load(open(f"/home/oswaldhe/hmt_work/data/train/{tag}/val.pkl", "rb"))
s = val["pg19_8k"][0]
ids = torch.tensor(s["ids"][None].astype("int64"), device="cuda")
with torch.no_grad():
    for T in [2048, 4096, 8192]:
        h, _ = bb.hidden(input_ids=ids[:, :T])
        l, n, c = shifted_lm_loss(h.float(), ids[:, :T], bb.lm_head.weight.float())
        # loss on the last 1K tokens only (long-range use)
        l2, _, _ = shifted_lm_loss(h[:, -1024:].float(), ids[:, T - 1024:T], bb.lm_head.weight.float())
        print(f"T={T}: loss {l.item():.3f}  last-1K loss {l2.item():.3f}")

    # carry_state equivalence: [x1 x2] at once vs x1 then x2 with carried state
    x = ids[:, :2048]
    h_full, _ = bb.hidden(input_ids=x)
    car = StateCarrier(bb)
    car.reset()
    h1, _ = bb.hidden(input_ids=x[:, :1000], **car.kwargs())
    car.advance()
    h2, _ = bb.hidden(input_ids=x[:, 1000:], **car.kwargs())
    hh = torch.cat([h1, h2], 1)
    err = (hh.float() - h_full.float()).abs().max().item() / h_full.float().abs().max().item()
    print(f"carry_state rel max err {err:.4f}  (second-half rel err {((h2 - h_full[:, 1000:]).float().abs().mean() / h_full[:, 1000:].float().abs().mean()).item():.4f})")
    # decode from a carried-state cache == continuing normally
    car.advance()
    cache = car.make_cache()
    h3, _ = bb.hidden(input_ids=ids[:, 2048:2049], past_key_values=cache, use_cache=True)
    h_ref, _ = bb.hidden(input_ids=ids[:, :2049])
    print("decode-from-carried-cache rel err", ((h3[:, -1] - h_ref[:, -1]).float().abs().mean() / h_ref[:, -1].float().abs().mean()).item())

if bb.family == "complex_kda":
    import importlib
    mod = sys.modules[type(bb.lm).__module__]
    with torch.no_grad():
        h_k, _ = bb.hidden(input_ids=ids[:, :512])
        mod.USE_KERNEL = False
        h_t, _ = bb.hidden(input_ids=ids[:, :512])
        mod.USE_KERNEL = True
    print("ComplexKDA kernel vs torch rel err", ((h_k - h_t).float().abs().mean() / h_t.float().abs().mean()).item())

from hmt2.infer import greedy_generate
prompt = bb.prefix_ids + bb.tokenizer("The capital of France is", add_special_tokens=False)["input_ids"]
out = greedy_generate(bb, 12, input_ids=torch.tensor([prompt], device="cuda"), eos_ids={bb.tokenizer.eos_token_id})
print("gen:", repr(bb.tokenizer.decode(out)))
t = time.time()
with torch.no_grad():
    bb.hidden(input_ids=torch.randint(100, 20000, (1, 32768), device="cuda"))
torch.cuda.synchronize()
print(f"prefill 32K: {time.time() - t:.2f}s")
