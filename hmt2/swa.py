"""Sliding-window attention (SWA) baseline for the attention layers of a standard / hybrid model.

Blockwise implementation with O(T*W) memory (works for training, long prefill and decoding on ROCm, where SDPA has
no native window support): query block [s, s+W) attends to keys in [s-W+1, s+W) under a causal + window mask.
Recurrent layers of hybrid models (Qwen3.5 Gated DeltaNet) are untouched and keep reading the whole sequence.
Registered with transformers as attn_implementation="hmt_swa"; the window is `config.hmt_swa_window`.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def swa_attention_forward(module, query, key, value, attention_mask=None, dropout=0.0, scaling=None, **kwargs):
    W = int(getattr(module.config, "hmt_swa_window"))
    B, Hq, Tq, D = query.shape
    Tk = key.shape[2]
    G = Hq // key.shape[1]
    off = Tk - Tq  # tokens already in the cache
    if Tq == 1:
        k, v = key[:, :, -W:], value[:, :, -W:]
        if G > 1:
            k, v = k.repeat_interleave(G, 1), v.repeat_interleave(G, 1)
        out = F.scaled_dot_product_attention(query, k, v, scale=scaling)
        return out.transpose(1, 2).contiguous(), None
    outs = []
    dev = query.device
    bq = min(W, 2048)  # query rows per block (bounds the score buffer for large windows)
    for qs in range(0, Tq, bq):
        qe = min(Tq, qs + bq)
        a0, a1 = off + qs, off + qe            # absolute query positions
        ks, ke = max(0, a0 - W + 1), a1          # visible keys
        k, v = key[:, :, ks:ke], value[:, :, ks:ke]
        if G > 1:
            k, v = k.repeat_interleave(G, 1), v.repeat_interleave(G, 1)
        qp = torch.arange(a0, a1, device=dev)[:, None]
        kp = torch.arange(ks, ke, device=dev)[None]
        allowed = (kp <= qp) & (qp - kp < W)
        outs.append(F.scaled_dot_product_attention(query[:, :, qs:qe], k, v, attn_mask=allowed, scale=scaling))
    out = torch.cat(outs, 2)
    return out.transpose(1, 2).contiguous(), None


_REGISTERED = False


def register():
    global _REGISTERED
    if not _REGISTERED:
        from transformers import AttentionInterface
        AttentionInterface.register("hmt_swa", swa_attention_forward)
        _REGISTERED = True
