"""episodic_budget (v2.5) checks on the Qwen3.5-4B v2.2 checkpoint (GPU).

  dump  OUT : prefill (budget off) on fixed inputs -> OUT (run in a checkout of the previous commit, then in this tree)
  check REF : (1) budget off is bit-identical to REF (the refactor changes nothing), (2) KV bytes / token match the
              model config, (3) with episodic_budget=6144 the final pass + index + queries + memory cache <= 6144 tokens
              of KV at every length (analytic, from the selected chunks), and how many chunks each setting re-reads.
"""
import sys, json, torch
import hmt2
print("hmt2 from", hmt2.__file__)
from hmt2.infer import EvalModel

CK = "/home/oswaldhe/hmt_work/ckpt/q4b_hmt_v22"
LENS = [8192, 20000, 65536]


def inputs(L, seed):
    g = torch.Generator().manual_seed(seed)
    # natural-ish: random ids with repeated spans (so probe scores are not uniform), same on every run
    base = torch.randint(1000, 20000, (L,), generator=g)
    for a in range(0, L - 512, 3000):
        base[a + 256:a + 512] = base[a:a + 256]
    return base[None].cuda()


def prefill(m, ids):
    m.model.probe.keep_last = True
    with torch.no_grad():
        inp, aux = m.model.prefill(ids)
    return inp, aux


mode, path = sys.argv[1], sys.argv[2]
m = EvalModel({"ckpt": CK, "mode": "hmt"})
if mode == "dump":
    out = {}
    for i, L in enumerate(LENS):
        inp, aux = prefill(m, inputs(L, i))
        out[L] = {"inp": inp.float().cpu(), "chunks": aux.get("ep_chunks")}
    torch.save(out, path)
    print("dumped", {L: (tuple(v["inp"].shape), len(v["chunks"] or [])) for L, v in out.items()})
    sys.exit(0)

ref = torch.load(path)
ok = True
for i, L in enumerate(LENS):
    inp, aux = prefill(m, inputs(L, i))
    same = torch.equal(inp.float().cpu(), ref[L]["inp"]) and aux.get("ep_chunks") == ref[L]["chunks"]
    print(f"[budget off] L={L}: identical to previous commit: {same}  chunks={len(aux['ep_chunks'])}")
    ok &= same

H = m.model
kvb = H._kv_bytes_per_token()
tc = getattr(H.bb.lm.config, "text_config", H.bb.lm.config)
n_attn = sum(1 for t in tc.layer_types if t == "full_attention")
expect = n_attn * 2 * tc.num_key_value_heads * tc.head_dim * 2
print(f"KV bytes/token {kvb} (config: {n_attn} attention layers x 2 x {tc.num_key_value_heads} kv heads x "
      f"{tc.head_dim} x 2 B = {expect})")
ok &= kvb == expect

H.cfg.episodic_budget = 6144
cfg = H.cfg
for i, L in enumerate(LENS + [131072]):
    ids = inputs(L, i)
    inp, aux = prefill(m, ids)
    akeys, Qs = H.probe.last
    over = H._nbytes(akeys) + H._nbytes(Qs)
    # final pass tokens = everything fed to the final segment (memory + re-read with separators + sensory + segment)
    fin = inp.shape[1]
    n_mem = L // cfg.segment_len  # upper bound on cached memories (one per earlier segment)
    mem_b = n_mem * cfg.num_mem * H.bb.embed_tokens.weight.shape[1] * H.bb.embed_tokens.weight.element_size()
    used = fin + -(-(over + mem_b) // kvb)
    print(f"[budget 6144] L={L}: chunks={len(aux['ep_chunks'])} final-pass tokens={fin} index+queries={over/1e6:.1f} MB "
          f"-> KV-equivalent {used} <= 6144: {used <= 6144}  (budget left for re-read {float(aux['ep_budget_tok']):.0f})")
    ok &= used <= 6144
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
