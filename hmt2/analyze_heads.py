"""Per-head retrieval quality of the attention probe on TRAINING-distribution synthetic data (hmt2/data.py val split,
never RULER).  For each (probed layer, kv head) rank past chunks by that head's attention mass and report how often
the evidence chunk is in the top-k.  Used to pick a compact probe head subset.

python -m hmt2.analyze_heads --ckpt $HMT_WORK/ckpt/q08_hmt_v21_L2k --sets synth_16k synth_32k
"""
import argparse, json, os, pickle
import torch
from hmt2.infer import EvalModel
from hmt2.probe import AttnProbe

p = argparse.ArgumentParser()
p.add_argument("--ckpt", default=None)
p.add_argument("--backbone", default=None, help="without --ckpt: analyse the base backbone wrapped in HMT")
p.add_argument("--layers", type=int, default=6, help="probe the last n token-mixing layers")
p.add_argument("--hmt", default="{}", help="extra HMTConfig overrides (json)")
p.add_argument("--val", default=None, help="val.pkl path (default: from the backbone's tokenizer data dir)")
p.add_argument("--sets", nargs="+", default=["synth_16k", "synth_32k"])
p.add_argument("--k", type=int, default=12)
p.add_argument("--out", default=None)
a = p.parse_args()
ov = {"episodic_attn": a.layers, "episodic_topk": 24, **json.loads(a.hmt)}
spec = {"ckpt": a.ckpt, "mode": "hmt", "hmt": ov} if a.ckpt else {"backbone": a.backbone, "mode": "hmt", "hmt": ov}
m = EvalModel(spec)
bbname = json.load(open(os.path.join(a.ckpt, "meta.json")))["backbone"] if a.ckpt else a.backbone
val = pickle.load(open(a.val or os.path.join(os.environ["HMT_WORK"], "data/train", bbname.replace("/", "__") + "_L16384", "val.pkl"), "rb"))
c = m.model.cfg.episodic_chunk
probe = m.model.probe
probe.keep_last = True
hits, n = None, 0
store = []  # (per-head chunk scores [H_total, n_ch], targets)
for name in a.sets:
    for smp in val[name]:
        P = smp["prompt_len"]
        ids = torch.tensor(smp["ids"][None, :P].astype("int64"), device="cuda")
        with torch.no_grad():
            m.model.prefill(ids)
        akeys, Qs = probe.last
        T = sum(x.shape[0] for x in akeys[0])
        tgt = sorted(set(e // c for e in smp["evidence"] if e < T))
        if not tgt:
            continue
        n += 1
        res, per_head = [], []
        for li in range(probe.n):
            K = torch.cat(akeys[li], 0).float()
            Q = Qs[li].float()
            Hkv, Hq = K.shape[1], Q.shape[1]
            G = Hq // Hkv
            for h in range(Hkv):
                lg = torch.einsum("ngd,td->gnt", Q[:, h * G:(h + 1) * G] * probe.scale, K[:, h])
                mass = lg.softmax(-1).sum((0, 1))
                nch = (T + c - 1) // c
                ch = torch.nn.functional.pad(mass, (0, nch * c - T)).view(nch, c).sum(-1)
                top = ch.topk(min(a.k, nch)).indices.tolist()
                res.append(float(all(t in top for t in tgt)))
                per_head.append(ch.cpu())
        names = [f"{li}:{h}" for li in range(probe.n) for h in range(torch.cat(akeys[li], 0).shape[1])]
        store.append((torch.stack(per_head), tgt))
        hits = res if hits is None else [x + y for x, y in zip(hits, res)]
rates = {nm: round(hv / n, 3) for nm, hv in zip(names, hits)}
print("n samples", n)
for k_, v in sorted(rates.items(), key=lambda x: -x[1]):
    print(k_, v)
order = [names.index(k_) for k_, _ in sorted(rates.items(), key=lambda x: -x[1])]
combo = {}
for nh in [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]:
    if nh > len(order):
        break
    sel = order[:nh]
    h = 0
    for ch_all, tgt in store:
        sc = ch_all[sel].sum(0)
        top = sc.topk(min(a.k, sc.numel())).indices.tolist()
        h += float(all(t in top for t in tgt))
    combo[nh] = round(h / n, 3)
print("combined top-n heads recall@k:", combo)
best = max(combo, key=lambda x: (combo[x], -x))
print("chosen n_heads:", best, "heads:", ",".join(names[i] for i in order[:best]))
if a.out:
    json.dump({"n": n, "recall_at_k": rates, "k": a.k, "sets": a.sets, "combined": combo, "chosen_n": best,
               "chosen_heads": ",".join(names[i] for i in order[:best])}, open(a.out, "w"), indent=1)
