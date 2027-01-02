"""Inference profile: where does prefill + decode time go, for HMT and for its baseline (same inputs as
bench_efficiency: random ids, prefill then 32 greedy tokens).

python -m hmt2.prof_infer --spec '<json>' --L 32768 131072 [--kernels 30] [--out file.json]
Prints, per length: wall time (prefill / final pass / decode), HMT phase times (synchronising timers), and a kernel
table (torch.profiler, self device time) plus total CPU-side time, so launch-bound vs compute-bound is visible.
"""
from __future__ import annotations

import argparse
import json
import time

import torch

import hmt2.hmt as H
from hmt2.bench_efficiency import _decode, _free, _trim_swa
from hmt2.infer import EvalModel


@torch.no_grad()
def run(m, ids, new_tokens=32, chunk=8192):
    t = {}
    torch.cuda.synchronize(); t0 = time.time()
    if m.mode == "hmt":
        inp, aux = m.model.prefill(ids)
        torch.cuda.synchronize(); t["prefill"] = time.time() - t0
        h, pkv = m.bb.hidden(inputs_embeds=inp, past_key_values=aux.get("init_cache"), use_cache=True)
        torch.cuda.synchronize(); t["final_pass"] = time.time() - t0 - t["prefill"]
        W = 0
    else:
        W = m.swa or 0
        step = min(chunk, W) if W else chunk
        pkv = None
        for a in range(0, ids.shape[1], step):
            h, pkv = m.bb.hidden(input_ids=ids[:, a:a + step], past_key_values=pkv, use_cache=True)
            if W:
                _trim_swa(pkv, W)
        torch.cuda.synchronize(); t["prefill"] = time.time() - t0
    t1 = time.time()
    _decode(m.bb, h[:, -1:], pkv, new_tokens, W)
    torch.cuda.synchronize(); t["decode"] = time.time() - t1
    t["total"] = time.time() - t0
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--L", type=int, nargs="+", default=[32768, 131072])
    ap.add_argument("--kernels", type=int, default=30)
    ap.add_argument("--no_profile", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    m = EvalModel(json.loads(a.spec))
    res = {}
    for L in a.L:
        ids = torch.randint(1000, 20000, (1, L), device="cuda", generator=torch.Generator("cuda").manual_seed(0))
        _free(m); run(m, ids[:, :8192])  # warm-up (autotuning)
        _free(m); w = run(m, ids)         # wall time, no instrumentation
        r = {"wall": w}
        if m.mode == "hmt":
            _free(m); H.PROF = {}
            run(m, ids)
            r["phases"] = {k: round(v[0], 3) for k, v in H.PROF.items()}
            r["phase_calls"] = {k: v[1] for k, v in H.PROF.items()}
            H.PROF = None
        print(f"L={L} wall {json.dumps({k: round(v, 3) for k, v in w.items()})}", flush=True)
        if "phases" in r:
            print(f"L={L} phases {json.dumps(r['phases'])} calls {json.dumps(r['phase_calls'])}", flush=True)
        if not a.no_profile:
            _free(m)
            from torch.profiler import profile, ProfilerActivity
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                run(m, ids)
            ka = prof.key_averages()
            key = "self_device_time_total" if hasattr(ka[0], "self_device_time_total") else "self_cuda_time_total"
            dev = sum(getattr(e, key) for e in ka) / 1e6
            print(f"L={L} profiled: total self device time {dev:.2f} s", flush=True)
            print(ka.table(sort_by=key, row_limit=a.kernels, max_name_column_width=70), flush=True)
            r["device_total_s"] = dev
            r["top"] = [{"name": e.key[:120], "dev_s": getattr(e, key) / 1e6, "calls": e.count} for e in
                        sorted(ka, key=lambda e: -getattr(e, key))[:a.kernels]]
        res[L] = r
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
