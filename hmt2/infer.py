"""Inference wrappers shared by the RULER / LongBench evaluators.

A model spec is a dict:
  {"backbone": hf_name, "ckpt": optional dir saved by hmt2/train.py, "mode": "base" | "trunc" | "hmt",
   "max_len": int (trunc / base context cap), "hmt": optional HMTConfig overrides}
"""
from __future__ import annotations

import json
import os
import subprocess

import torch

from hmt2.backbone import load_backbone
from hmt2.hmt import HMT, HMTConfig


@torch.no_grad()
def greedy_generate(bb, max_new_tokens, input_ids=None, inputs_embeds=None, eos_ids=(), stop_ids=(), init_cache=None):
    h, pkv = bb.hidden(input_ids=input_ids, inputs_embeds=inputs_embeds, use_cache=True, past_key_values=init_cache)
    nxt = bb.logits(h[:, -1]).argmax(-1)
    out = []
    for _ in range(max_new_tokens):
        tok = int(nxt.item())
        if tok in eos_ids:
            break
        out.append(tok)
        if tok in stop_ids:
            break
        h, pkv = bb.hidden(input_ids=nxt[:, None], past_key_values=pkv, use_cache=True)
        nxt = bb.logits(h[:, -1]).argmax(-1)
    return out


def _merge_hf_caches(caches, lens):
    """Merge B=1 transformers DynamicCaches (attention KV left-padded to the max length, recurrent states stacked)."""
    import copy
    import torch.nn.functional as F
    Tm = max(lens)
    base = caches[0]
    merged = copy.copy(base)
    layers = []
    for li, L0 in enumerate(base.layers):
        Ls = [c.layers[li] for c in caches]
        L = copy.copy(L0)
        if hasattr(L0, "recurrent_states"):
            L.conv_states = {k: torch.cat([x.conv_states[k] for x in Ls], 0) for k in L0.conv_states}
            L.recurrent_states = {k: torch.cat([x.recurrent_states[k] for x in Ls], 0) for k in L0.recurrent_states}
            for a in ("is_conv_states_initialized", "is_recurrent_states_initialized", "has_previous_state"):
                if hasattr(L0, a):
                    setattr(L, a, dict(getattr(L0, a)))
            if torch.is_tensor(getattr(L0, "cumulative_length_linear", None)):
                # token counter drives cache_position / mask alignment: use the padded (merged) length
                L.cumulative_length_linear = torch.full_like(L0.cumulative_length_linear, Tm)
        elif hasattr(L0, "keys") and torch.is_tensor(L0.keys):
            L.keys = torch.cat([F.pad(x.keys, (0, 0, Tm - n, 0)) for x, n in zip(Ls, lens)], 0)
            L.values = torch.cat([F.pad(x.values, (0, 0, Tm - n, 0)) for x, n in zip(Ls, lens)], 0)
        else:
            raise NotImplementedError(type(L0))
        layers.append(L)
    merged.layers = layers
    return merged


def _cat_state(xs):
    x0 = xs[0]
    if x0 is None:
        return None
    if torch.is_tensor(x0):
        return torch.cat(xs, 0)
    if isinstance(x0, (tuple, list)):
        return type(x0)(_cat_state([x[i] for x in xs]) for i in range(len(x0)))
    if isinstance(x0, dict):
        return {k: _cat_state([x[k] for x in xs]) for k in x0}
    return x0  # ints / bools (offsets, layout flags)


def _merge_recurrent_caches(caches):
    """Batch B=1 caches of purely recurrent models (fla Cache / ComplexKDACache): stack every state on dim 0.
    No positions or padding are involved, so samples with different prefill lengths can be decoded together."""
    import copy
    c0 = caches[0]
    merged = copy.copy(c0)
    if hasattr(c0, "states") and isinstance(c0.states, dict):  # ComplexKDACache
        merged.states = {li: _cat_state([c.states[li] for c in caches]) for li in c0.states}
        return merged
    if hasattr(c0, "layers"):  # fla Cache
        layers = []
        for li, L0 in enumerate(c0.layers):
            L = copy.copy(L0)
            L.state = _cat_state([c.layers[li].state for c in caches])
            layers.append(L)
        merged.layers = layers
        return merged
    raise NotImplementedError(type(c0))


_RECURRENT_MERGE_OK = None  # None = not yet verified in this process


@torch.no_grad()
def greedy_generate_batch(bb, max_new_tokens, seqs, is_embeds, pad_id, eos_ids=(), stop_ids=(), init_caches=None):
    """Per-sample prefill (fast un-padded attention), then batched decoding over merged caches.
    seqs: list of 1-D id lists or [T_i, d] embedding tensors."""
    from transformers.cache_utils import DynamicCache
    B = len(seqs)
    dev = bb.embed_tokens.weight.device
    caches, firsts, lens = [], [], []
    for si, x in enumerate(seqs):
        ic = init_caches[si] if init_caches is not None else None
        if is_embeds:
            h, pkv = bb.hidden(inputs_embeds=x[None].to(dev), use_cache=True, past_key_values=ic)
            lens.append(x.shape[0])
        else:
            h, pkv = bb.hidden(input_ids=torch.tensor([x], device=dev), use_cache=True)
            lens.append(len(x))
        caches.append(pkv)
        firsts.append(bb.logits(h[:, -1]).argmax(-1))
    if B > 1 and not isinstance(caches[0], DynamicCache) and bb.family in ("fla", "complex_kda"):
        return _decode_recurrent_batch(bb, max_new_tokens, caches, firsts, eos_ids, stop_ids)
    if B == 1 or not isinstance(caches[0], DynamicCache):
        outs = []
        for b in range(B):  # sequential fallback
            outs.append(_decode_one(bb, max_new_tokens, caches[b], firsts[b], eos_ids, stop_ids))
        return outs
    pkv = _merge_hf_caches(caches, lens)
    del caches
    Tm = max(lens)
    mask = torch.zeros(B, Tm, dtype=torch.long, device=dev)
    for b, n in enumerate(lens):
        mask[b, Tm - n:] = 1
    pos = torch.tensor(lens, device=dev)
    nxt = torch.cat(firsts)
    outs = [[] for _ in range(B)]
    done = [False] * B
    for _ in range(max_new_tokens):
        for b, t in enumerate(nxt.tolist()):
            if done[b]:
                continue
            if t in eos_ids:
                done[b] = True
                continue
            outs[b].append(t)
            if t in stop_ids:
                done[b] = True
        if all(done):
            break
        mask = torch.cat([mask, mask.new_ones(B, 1)], 1)
        h, pkv = bb.hidden(input_ids=nxt[:, None], attention_mask=mask, position_ids=pos[:, None],
                           past_key_values=pkv, use_cache=True)
        pos = pos + 1
        nxt = bb.logits(h[:, -1]).argmax(-1)
    return outs


def _decode_recurrent_batch(bb, max_new_tokens, caches, firsts, eos_ids, stop_ids):
    """Batched decoding for recurrent models; verified once against per-sample decoding, else falls back."""
    import copy
    global _RECURRENT_MERGE_OK
    B = len(caches)
    if _RECURRENT_MERGE_OK is False:
        return [_decode_one(bb, max_new_tokens, caches[b], firsts[b], eos_ids, stop_ids) for b in range(B)]
    check = _RECURRENT_MERGE_OK is None
    ref = None
    if check:  # decode the first two samples alone on deep copies of their caches
        ref = [_decode_one(bb, max_new_tokens, copy.deepcopy(caches[b]), firsts[b], eos_ids, stop_ids) for b in range(2)]
    try:
        pkv = _merge_recurrent_caches(caches)
        nxt = torch.cat(firsts)
        outs = [[] for _ in range(B)]
        done = [False] * B
        for _ in range(max_new_tokens):
            for b, t in enumerate(nxt.tolist()):
                if done[b]:
                    continue
                if t in eos_ids:
                    done[b] = True
                    continue
                outs[b].append(t)
                if t in stop_ids:
                    done[b] = True
            if all(done):
                break
            h, pkv = bb.hidden(input_ids=nxt[:, None], past_key_values=pkv, use_cache=True)
            nxt = bb.logits(h[:, -1]).argmax(-1)
    except Exception as e:  # pragma: no cover
        print(f"[recurrent batched decode disabled: {e!r}]", flush=True)
        _RECURRENT_MERGE_OK = False
        return [_decode_one(bb, max_new_tokens, caches[b], firsts[b], eos_ids, stop_ids) for b in range(B)]
    if check:
        agree = all(o[:16] == r[:16] for o, r in zip(outs[:2], ref))
        _RECURRENT_MERGE_OK = bool(agree)
        print(f"[recurrent batched decode check: {'OK' if agree else 'MISMATCH -> per-sample decoding'}]", flush=True)
        if not agree:
            return ref + [_decode_one(bb, max_new_tokens, caches[b], firsts[b], eos_ids, stop_ids) for b in range(2, B)]
    return outs


def _decode_one(bb, max_new_tokens, pkv, nxt, eos_ids, stop_ids):
    out = []
    for _ in range(max_new_tokens):
        tok = int(nxt.item())
        if tok in eos_ids:
            break
        out.append(tok)
        if tok in stop_ids:
            break
        h, pkv = bb.hidden(input_ids=nxt[:, None], past_key_values=pkv, use_cache=True)
        nxt = bb.logits(h[:, -1]).argmax(-1)
    return out


def _src_md5():
    import hashlib
    d = os.path.dirname(os.path.abspath(__file__))
    return {f: hashlib.md5(open(os.path.join(d, f), "rb").read()).hexdigest()[:12]
            for f in ("hmt.py", "probe.py", "state.py", "infer.py") if os.path.exists(os.path.join(d, f))}


_SRC_MD5 = _src_md5()  # at import: what this process actually runs


def run_meta(model):
    """Provenance for result directories: git commit + resolved model config."""
    try:
        sha = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "HEAD"],
                             capture_output=True, text=True).stdout.strip()
        # pathspec "." = this directory (hmt2/); the old "hmt2" resolved to hmt2/hmt2 and never saw a change (review
        # 2027-01-02 #4). Also record content hashes of the algorithm files as loaded.
        dirty = bool(subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "status", "--porcelain",
                                     "--", "."], capture_output=True, text=True).stdout.strip())
    except Exception:
        sha, dirty = "unknown", None
    return {"git": sha, "dirty": dirty, "src_md5": _SRC_MD5, **model.resolved}


def middle_truncate(ids, max_len):
    if max_len is None or len(ids) <= max_len:
        return ids
    half = max_len // 2
    return ids[:half] + ids[-(max_len - half):]


class EvalModel:
    def __init__(self, spec, device="cuda"):
        self.spec = spec
        self.mode = spec.get("mode", "base")
        ckpt = spec.get("ckpt")
        hmt_cfg = None
        swa = spec.get("swa_window", 0)
        if ckpt:
            meta = json.load(open(os.path.join(ckpt, "meta.json")))
            backbone = meta["backbone"]
            swa = swa or meta.get("swa_window", 0)
            if meta.get("hmt") is not None:
                from dataclasses import fields as _f
                known = {f.name for f in _f(HMTConfig)}
                hmt_cfg = HMTConfig(**{k: v for k, v in meta["hmt"].items() if k in known})
        else:
            backbone = spec["backbone"]
        if self.mode == "hmt" and hmt_cfg is None:
            hmt_cfg = HMTConfig()
        if hmt_cfg is not None and spec.get("hmt"):
            for k, v in spec["hmt"].items():
                if not hasattr(hmt_cfg, k):
                    raise KeyError(f"unknown HMTConfig override: {k}")
                setattr(hmt_cfg, k, v)
        known_spec = {"backbone", "ckpt", "mode", "max_len", "hmt", "swa_window"}
        bad = set(spec) - known_spec
        if bad:
            raise KeyError(f"unknown spec keys: {bad}")
        self.resolved = {"backbone": backbone, "mode": self.mode, "swa_window": swa,
                         "hmt": hmt_cfg.to_dict() if hmt_cfg is not None else None, "spec": spec}
        self.swa = swa
        self.bb = load_backbone(backbone, dtype=torch.bfloat16, swa_window=swa)
        self.tok = self.bb.tokenizer
        if self.mode == "hmt":
            self.model = HMT(self.bb, hmt_cfg)
        else:
            self.model = self.bb
        if ckpt:
            sd = torch.load(os.path.join(ckpt, "model.pt"), map_location="cpu", weights_only=True)
            if self.mode == "hmt":
                missing, unexpected = self.model.load_state_dict(sd, strict=False)
            else:
                sd = {k[3:] if k.startswith("bb.") else k: v for k, v in sd.items() if not k.startswith(("mem_", "sum_", "wq.", "wk."))}
                missing, unexpected = self.model.load_state_dict(sd, strict=False)
            missing = [m for m in missing if "rotary" not in m]
            if self.mode == "hmt" and meta.get("mode") == "base":  # base checkpoint wrapped in (untrained) HMT
                missing = [m for m in missing if m.startswith("bb.")]
            assert not unexpected, unexpected[:10]
            assert not missing, missing[:10]
        self.model.to(device=device, dtype=torch.bfloat16).eval()
        eos = self.tok.eos_token_id
        self.eos_ids = set([eos] if isinstance(eos, int) else list(eos or []))
        gen_eos = getattr(self.bb.lm.generation_config, "eos_token_id", None)
        if gen_eos is not None:
            self.eos_ids |= set([gen_eos] if isinstance(gen_eos, int) else gen_eos)
        self.device = device

    def encode(self, text):
        return self.bb.prefix_ids + self.tok(text, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def generate_ids(self, ids, max_new_tokens, stop_ids=()):
        if self.mode in ("base", "trunc"):
            ids = middle_truncate(ids, self.spec.get("max_len"))
            x = torch.tensor([ids], device=self.device)
            return greedy_generate(self.bb, max_new_tokens, input_ids=x, eos_ids=self.eos_ids, stop_ids=stop_ids)
        x = torch.tensor([ids], device=self.device)
        inp, aux = self.model.prefill(x)
        return greedy_generate(self.bb, max_new_tokens, inputs_embeds=inp, eos_ids=self.eos_ids, stop_ids=stop_ids,
                               init_cache=aux.get("init_cache"))

    @torch.no_grad()
    def generate_batch(self, texts, max_new_tokens, stop_ids=()):
        """Batched generation; returns [(text, n_input_tokens)]."""
        ids_list = [self.encode(t) for t in texts]
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        if self.mode in ("base", "trunc"):
            seqs = [middle_truncate(ids, self.spec.get("max_len")) for ids in ids_list]
            if self.swa:  # custom SWA kernel ignores padding masks -> no merged-cache batching
                outs = [greedy_generate(self.bb, max_new_tokens, input_ids=torch.tensor([x], device=self.device),
                                        eos_ids=self.eos_ids, stop_ids=stop_ids) for x in seqs]
            else:
                outs = greedy_generate_batch(self.bb, max_new_tokens, seqs, False, pad, self.eos_ids, stop_ids)
        else:
            seqs, caches = [], []
            self.last_recalled = []
            c = getattr(self.model.cfg, "episodic_chunk", 128)
            for ids in ids_list:
                inp, aux = self.model.prefill(torch.tensor([ids], device=self.device))
                seqs.append(inp[0])
                caches.append(aux.get("init_cache"))
                ch = aux.get("ep_chunks") or []
                self.last_recalled.append(self.tok.decode([t for j in ch for t in ids[j * c:(j + 1) * c]]))
            outs = greedy_generate_batch(self.bb, max_new_tokens, seqs, True, pad, self.eos_ids, stop_ids,
                                         init_caches=caches)
        return [(self.tok.decode(o, skip_special_tokens=True), len(ids)) for o, ids in zip(outs, ids_list)]

    def generate(self, text, max_new_tokens, stop_ids=()):
        ids = self.encode(text)
        out = self.generate_ids(ids, max_new_tokens, stop_ids)
        return self.tok.decode(out, skip_special_tokens=True), len(ids)
