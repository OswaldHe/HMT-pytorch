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


def run_one(m, L, new_tokens, reps):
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
                torch.cuda.synchronize()
                t1 = time.time()
                out = greedy_generate(m.bb, new_tokens, input_ids=ids, eos_ids=set())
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
    results = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for sp in a.spec:
        name, js = sp.split("=", 1)
        m = EvalModel(json.loads(js))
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
        del m
        torch.cuda.empty_cache()
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(results, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
