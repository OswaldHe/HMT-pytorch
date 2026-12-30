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
p.add_argument("--ckpt", required=True)
p.add_argument("--sets", nargs="+", default=["synth_16k", "synth_32k"])
p.add_argument("--k", type=int, default=12)
p.add_argument("--out", default=None)
a = p.parse_args()
m = EvalModel({"ckpt": a.ckpt, "mode": "hmt", "hmt": {"episodic_attn": 6, "episodic_topk": 24}})
meta = json.load(open(os.path.join(a.ckpt, "meta.json")))
val = pickle.load(open(os.path.join(os.environ["HMT_WORK"], "data/train", meta["backbone"].replace("/", "__") + "_L16384", "val.pkl"), "rb"))
c = m.model.cfg.episodic_chunk
probe = m.model.probe
hits, n = None, 0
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
        res = []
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
        hits = res if hits is None else [x + y for x, y in zip(hits, res)]
rates = {f"{li}:{h}": round(hits[li * 2 + h] / n, 3) for li in range(probe.n) for h in range(2)}
print("n samples", n)
for k_, v in sorted(rates.items(), key=lambda x: -x[1]):
    print(k_, v)
if a.out:
    json.dump({"n": n, "recall_at_k": rates, "k": a.k, "sets": a.sets}, open(a.out, "w"), indent=1)
