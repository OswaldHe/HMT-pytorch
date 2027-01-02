"""Diagnostic: which live GPU tensors make up the measured persistent state (bench_efficiency.run_one) of an arm.

python -m hmt2.state_breakdown --spec name='{"ckpt": ..., "mode": "hmt"}' --lengths 8192 131072
Groups: decode cache (KV of attention layers / recurrent + conv states), HMT carrier (carried recurrent states),
probe keys (episodic index), memory cache, other."""
from __future__ import annotations

import argparse
import gc
import json

import torch

from hmt2.bench_efficiency import _free
from hmt2.infer import EvalModel


def _tensors(obj, seen, out, tag, depth=0):
    if depth > 6:
        return
    if torch.is_tensor(obj):
        if obj.is_cuda and id(obj) not in seen:
            seen.add(id(obj))
            out.setdefault(tag, []).append(obj)
        return
    if isinstance(obj, dict):
        for v in obj.values():
            _tensors(v, seen, out, tag, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _tensors(v, seen, out, tag, depth + 1)
    elif hasattr(obj, "__dict__") and not isinstance(obj, torch.nn.Module):
        for v in vars(obj).values():
            _tensors(v, seen, out, tag, depth + 1)


def mb(ts):
    seen, tot = set(), 0
    for t in ts:
        st = t.untyped_storage()
        key = (st.data_ptr(), st.nbytes())
        if key not in seen:
            seen.add(key)
            tot += st.nbytes()
    return tot / 1e6


@torch.no_grad()
def one(m, L):
    ids = torch.randint(1000, 20000, (1, L), device="cuda")
    _free(m)
    base = torch.cuda.memory_allocated()
    if m.mode == "hmt":
        if m.model.probe is not None:
            m.model.probe.keep_last = True
        inp, aux = m.model.prefill(ids)
        h, pkv = m.bb.hidden(inputs_embeds=inp, past_key_values=aux.get("init_cache"), use_cache=True)
        n_final = inp.shape[1]
        del inp, aux
    else:
        from hmt2.bench_efficiency import _trim_swa
        W = m.swa or 0
        step = min(8192, W) if W else 8192
        pkv = None
        for a in range(0, L, step):
            h, pkv = m.bb.hidden(input_ids=ids[:, a:a + step], past_key_values=pkv, use_cache=True)
            if W:
                _trim_swa(pkv, W)
        n_final = None
    h = h[:, -1:].clone()
    del ids
    gc.collect()
    torch.cuda.synchronize()
    total = (torch.cuda.memory_allocated() - base) / 1e6
    seen, groups = set(), {}
    _tensors(h, seen, groups, "last hidden")
    kv, rec = [], []
    for layer in getattr(pkv, "layers", []):
        for k, v in vars(layer).items():
            dst = kv if k in ("keys", "values") else rec
            _tensors(v, set(), {"x": dst}, "x")
    groups["decode cache: attention KV"] = kv
    groups["decode cache: recurrent/conv"] = rec
    if m.mode == "hmt":
        mod = m.model
        if mod.carrier is not None:
            _tensors(mod.carrier.cur, seen, groups, "carrier.cur (carried states)")
            _tensors(mod.carrier.nxt, seen, groups, "carrier.nxt")
        if mod.probe is not None:
            _tensors(getattr(mod.probe, "last", None), seen, groups, "probe.last (episodic keys + queries)")
            _tensors(getattr(mod.probe, "buf", None), seen, groups, "probe.buf")
    res = {k: round(mb(v), 1) for k, v in groups.items() if v}
    res["TOTAL measured"] = round(total, 1)
    res["unattributed"] = round(total - sum(v for k, v in res.items() if k != "TOTAL measured"), 1)
    res["final segment tokens"] = n_final
    del h, pkv
    _free(m)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spec", action="append", required=True)
    p.add_argument("--lengths", type=int, nargs="+", default=[8192, 131072])
    a = p.parse_args()
    for sp in a.spec:
        name, js = sp.split("=", 1)
        m = EvalModel(json.loads(js))
        for L in a.lengths:
            print("BREAKDOWN", name, L, json.dumps(one(m, L)), flush=True)
        del m
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
