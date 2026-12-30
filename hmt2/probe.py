"""Attention-guided episodic recall: score past chunks with the backbone's *own* query/key projections.

The pretrained attention already knows how to locate relevant content (the full-attention baseline finds needles at
128K).  We record the position-free part of the pre-RoPE keys of past tokens (captured during the normal segment
passes, no extra compute) and the queries of the last prompt tokens (one short probe pass), and rank past chunks by
softmax attention mass.  Qwen3.5 uses partial RoPE (first 25% of each head dim rotated), so dims [rot:] are content.
For recurrent backbones (fla GDN / GKA, ComplexKDA) the delta-rule q/k (after the short conv) are content-based
already.  No new parameters, no lexical matching.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


class AttnProbe:
    def __init__(self, backbone, n_layers, heads="", int8=False):
        self.mode = None
        self.buf = {}
        self.layers = []
        self.int8 = int8
        fam = backbone.family
        if fam == "qwen3_5":
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention
            mods = [m for m in backbone.lm.modules() if isinstance(m, Qwen3_5Attention)]
            cfg = backbone.lm.config
            tc = getattr(cfg, "text_config", cfg)
            rp = getattr(tc, "rope_parameters", None) or {}
            prf = rp.get("partial_rotary_factor", getattr(tc, "partial_rotary_factor", 1.0))
            hd = mods[0].head_dim
            self.rot = int(hd * prf)
            self.scale = hd ** -0.5
            self.l2 = False
            sel = mods[-n_layers:]
            self.n_kv = mods[0].config.num_key_value_heads if hasattr(mods[0], "config") else None
            for li, m in enumerate(sel):
                m.q_norm.register_forward_hook(self._hook(li, "q", None))
                m.k_norm.register_forward_hook(self._hook(li, "k", None))
        else:
            # recurrent token mixers: q/k after the short convolution (content keys, l2-normalised in the kernels)
            mods = [blk.attn for blk in backbone.decoder.layers]
            sel = mods[-n_layers:]
            self.rot = 0
            self.l2 = True
            m0 = sel[0]
            hd = getattr(m0, "head_k_dim", None) or getattr(m0, "head_dim", None)
            self.scale = 1.0 / 0.07  # temperature on cosine similarities
            self.n_kv = None
            for li, m in enumerate(sel):
                m.q_conv1d.register_forward_hook(self._hook(li, "q", hd))
                m.k_conv1d.register_forward_hook(self._hook(li, "k", hd))
        self.n = len(sel)
        # optional subset of kv heads per probed layer: "layer:head,layer:head" (layer index within the probed set)
        self.heads = None
        if heads:
            self.heads = {}
            for tok in heads.split(","):
                l, h = tok.split(":")
                self.heads.setdefault(int(l), []).append(int(h))

    def _hook(self, li, kind, head_dim):
        def h(mod, inp, out):
            if self.mode != kind:
                return
            x = (out[0] if isinstance(out, tuple) else out).detach()  # detach first: no autograd records
            with torch.no_grad():  # (gradient-checkpoint recompute must see identical saved tensors)
                if head_dim is not None:  # [B,T,H*D] -> [B,T,H,D]
                    x = x.view(*x.shape[:2], -1, head_dim)
                x = x[..., self.rot:]
                if self.l2:
                    x = F.normalize(x.float(), dim=-1)
                self.buf[li] = x.to(torch.bfloat16)
        return h

    def use_layer(self, li):
        return self.heads is None or li in self.heads

    def store(self, k, li):
        """Compact contiguous copy of one segment's keys [T, Hkv, D]: only the chosen heads, optionally int8."""
        if self.heads is not None:
            if li not in self.heads:
                return None
            k = k[:, self.heads[li]]
        return _quant(k) if self.int8 else k.contiguous().clone()

    def chunk_scores(self, Ks, Qs, c):
        """Ks: per layer, list of stored per-segment key blocks ([t, H, D] or int8 tuples), covering the past tokens in
        order; Qs: per layer [Nq, Hq, D].  Returns the softmax attention mass per past chunk (two passes over blocks,
        no concatenated copy)."""
        T = sum(_len(x) for x in Ks[0] if x is not None) if self.use_layer(0) else None
        if T is None:
            T = next(sum(_len(x) for x in kl) for li, kl in enumerate(Ks) if self.use_layer(li))
        n_ch = (T + c - 1) // c
        dev = Qs[0].device
        mass = torch.zeros(T, device=dev, dtype=torch.float32)
        for li, (blocks, Q) in enumerate(zip(Ks, Qs)):
            if not self.use_layer(li):
                continue
            if self.heads is not None:
                hs = self.heads[li]
                G = Q.shape[1] // (self.n_kv or Q.shape[1])
                Q = Q[:, [h * G + g for h in hs for g in range(G)]]
                Hkv = len(hs)
            else:
                Hkv = _shape(blocks[0])[1]
            G = Q.shape[1] // Hkv
            Qg = Q.view(Q.shape[0], Hkv, G, -1).float() * self.scale
            lse = None
            for blk in blocks:
                m = torch.logsumexp(torch.einsum("nkgd,tkd->kgnt", Qg, _deq(blk)), -1)
                lse = m if lse is None else torch.logaddexp(lse, m)
            a = 0
            for blk in blocks:
                t = _len(blk)
                lg = torch.einsum("nkgd,tkd->kgnt", Qg, _deq(blk))
                mass[a:a + t] += (lg - lse[..., None]).exp().sum((0, 1, 2))
                a += t
        mass = F.pad(mass, (0, n_ch * c - T))
        return mass.view(n_ch, c).sum(-1)


def _quant(k):
    k = k.float()
    sc = k.abs().amax(-1, keepdim=True).clamp(min=1e-6) / 127.0
    return (torch.round(k / sc).to(torch.int8).contiguous(), sc.to(torch.float16).contiguous())


def _shape(x):
    return x[0].shape if isinstance(x, tuple) else x.shape


def _len(x):
    return _shape(x)[0]


def _deq(x):
    if isinstance(x, tuple):
        return x[0].float() * x[1].float()
    return x.float()
