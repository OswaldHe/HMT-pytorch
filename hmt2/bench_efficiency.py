"""Inference efficiency: latency (prefill + decode) and peak GPU memory vs context length.

python -m hmt2.bench_efficiency --out $HMT_WORK/results/efficiency/qwen08.json \
    --spec base='{"ckpt": ".../q08_base_ft", "mode": "base"}' --spec hmt_v2c='{"ckpt": ".../q08_hmt_v2c_L2k", "mode": "hmt"}'
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch

from hmt2.infer import EvalModel, greedy_generate


def _trim_swa(pkv, W):
    for layer in pkv.layers:
        if hasattr(layer, "keys") and torch.is_tensor(getattr(layer, "keys", None)) and layer.keys.shape[2] > W:
            layer.keys = layer.keys[:, :, -W:].contiguous()
            layer.values = layer.values[:, :, -W:].contiguous()


@torch.no_grad()
def chunked_generate(m, ids, new_tokens, chunk):
    """Baseline inference with chunked prefill (bounded activations); SWA additionally keeps only the last W keys."""
    bb = m.bb
    W = m.swa or 0
    step = min(chunk, W) if W else chunk
    pkv = None
    for a in range(0, ids.shape[1], step):
        h, pkv = bb.hidden(input_ids=ids[:, a:a + step], past_key_values=pkv, use_cache=True)
        if W:
            _trim_swa(pkv, W)
    nxt = bb.logits(h[:, -1]).argmax(-1)
    for _ in range(new_tokens - 1):
        h, pkv = bb.hidden(input_ids=nxt[:, None], past_key_values=pkv, use_cache=True)
        if W:
            _trim_swa(pkv, W)
        nxt = bb.logits(h[:, -1]).argmax(-1)


def run_one(m, L, new_tokens, reps, chunk=8192):
    ids = torch.randint(1000, 20000, (1, L), device="cuda")
    res = []
    for r in range(reps + 1):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()
        torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            if m.mode == "hmt":
                inp, aux = m.model.prefill(ids)
                torch.cuda.synchronize()
                t1 = time.time()
                out = greedy_generate(m.bb, new_tokens, inputs_embeds=inp, eos_ids=set(), init_cache=aux.get("init_cache"))
            else:
                chunked_generate(m, ids, new_tokens, chunk)
        torch.cuda.synchronize()
        t2 = time.time()
        if r > 0:  # first rep = warm-up (kernel autotuning)
            res.append({"total_s": t2 - t0, "peak_gb": (torch.cuda.max_memory_allocated() - base_mem) / 1e9})
    return {"L": L, "total_s": min(x["total_s"] for x in res), "peak_extra_gb": max(x["peak_gb"] for x in res)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", action="append", required=True, help="name=json")
    p.add_argument("--lengths", type=int, nargs="+", default=[8192, 16384, 32768, 65536, 131072, 262144])
    p.add_argument("--new_tokens", type=int, default=32)
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    results = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for sp in a.spec:
        name, js = sp.split("=", 1)
        m = EvalModel(json.loads(js))
        results.setdefault("_meta", {})[name] = __import__("hmt2.infer", fromlist=["run_meta"]).run_meta(m)
        rows = []
        for L in a.lengths:
            try:
                r = run_one(m, L, a.new_tokens, a.reps)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                r = {"L": L, "total_s": None, "peak_extra_gb": None, "oom": True}
            rows.append(r)
            print(name, r, flush=True)
        results[name] = rows
        json.dump(results, open(a.out, "w"), indent=1)
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
