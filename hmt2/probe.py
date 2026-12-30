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
    def __init__(self, backbone, n_layers):
        self.mode = None
        self.buf = {}
        self.layers = []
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
            for li, m in enumerate(sel):
                m.q_conv1d.register_forward_hook(self._hook(li, "q", hd))
                m.k_conv1d.register_forward_hook(self._hook(li, "k", hd))
        self.n = len(sel)

    def _hook(self, li, kind, head_dim):
        def h(mod, inp, out):
            if self.mode != kind:
                return
            x = out[0] if isinstance(out, tuple) else out
            if head_dim is not None:  # [B,T,H*D] -> [B,T,H,D]
                x = x.view(*x.shape[:2], -1, head_dim)
            x = x[..., self.rot:]
            if self.l2:
                x = F.normalize(x.float(), dim=-1).to(torch.bfloat16)
            self.buf[li] = x.detach().to(torch.bfloat16)
        return h

    def chunk_scores(self, Ks, Qs, c):
        """Ks: per layer [T, Hkv, D] (past tokens); Qs: per layer [Nq, Hq, D].  Returns attention mass per chunk."""
        T = Ks[0].shape[0]
        n_ch = (T + c - 1) // c
        mass = torch.zeros(T, device=Ks[0].device, dtype=torch.float32)
        for K, Q in zip(Ks, Qs):
            Hkv, Hq = K.shape[1], Q.shape[1]
            G = Hq // Hkv
            Qg = Q.view(Q.shape[0], Hkv, G, -1)
            logits = torch.einsum("nkgd,tkd->kgnt", Qg.float(), K.float()) * self.scale
            mass += logits.softmax(-1).sum((0, 1, 2))
        mass = F.pad(mass, (0, n_ch * c - T))
        return mass.view(n_ch, c).sum(-1)
