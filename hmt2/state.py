"""Carry recurrent (linear-attention / SSM) state across HMT segments.

For hybrid (Qwen3.5: Gated DeltaNet + attention) and pure recurrent backbones the per-layer recurrent state is a
natural extra memory channel: attention layers only see the current segment window, while the recurrent layers keep
reading the whole history.  States flow *with gradient* across segments (BPTT).

Gradient checkpointing safety: the per-segment input states are passed as a fresh, never-mutated dict through the
model kwargs (`hmt_state_in`), so a recomputed layer forward during backward reads exactly the states it saw in the
forward pass.  Outputs are written to a fresh dict (`hmt_state_out`).
"""
from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F


def _qwen35_gdn_forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
    st_in = kwargs.pop("hmt_state_in", None)
    st_out = kwargs.pop("hmt_state_out", None)
    if st_in is None and st_out is None:
        return self._hmt_orig_forward(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    B, T, _ = hidden_states.shape
    prev = st_in.get(self.layer_idx) if st_in is not None else None
    mixed = self.in_proj_qkv(hidden_states).transpose(1, 2)  # [B, C, T]
    K = self.conv_kernel_size
    if prev is not None:
        conv_prev, rec_prev = prev
        x = torch.cat([conv_prev.to(mixed.dtype), mixed], -1)
    else:
        rec_prev = None
        x = F.pad(mixed, (K - 1, 0))
    new_conv = x[..., -(K - 1):]
    w = self.conv1d.weight.squeeze(1)
    y = F.conv1d(x, w.unsqueeze(1).to(x.dtype), None, groups=x.shape[1])
    y = F.silu(y).transpose(1, 2)
    q, k, v = torch.split(y, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    q = q.reshape(B, T, -1, self.head_k_dim)
    k = k.reshape(B, T, -1, self.head_k_dim)
    v = v.reshape(B, T, -1, self.head_v_dim)
    z = self.in_proj_z(hidden_states).reshape(B, T, -1, self.head_v_dim)
    beta = self.in_proj_b(hidden_states).sigmoid()
    g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(hidden_states).float() + self.dt_bias)
    if self.num_v_heads // self.num_k_heads > 1:
        r = self.num_v_heads // self.num_k_heads
        q = q.repeat_interleave(r, dim=2)
        k = k.repeat_interleave(r, dim=2)
    o, rec = chunk_gated_delta_rule(q, k, v, g=g, beta=beta, initial_state=rec_prev, output_final_state=True,
                                    use_qk_l2norm_in_kernel=True)
    if st_out is not None:
        st_out[self.layer_idx] = (new_conv, rec)
    o = self.norm(o.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim)).reshape(B, T, -1)
    return self.out_proj(o)


class StateCarrier:
    """Holds the recurrent state between segments; HMT calls reset() / advance() and passes kwargs()."""

    def __init__(self, backbone):
        self.bb = backbone
        self.layers = []
        if backbone.family == "qwen3_5":
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
            for mod in backbone.lm.modules():
                if isinstance(mod, Qwen3_5GatedDeltaNet):
                    if not hasattr(mod, "_hmt_orig_forward"):
                        mod._hmt_orig_forward = mod.forward
                        mod.forward = _qwen35_gdn_forward.__get__(mod)
                    self.layers.append(mod)
        else:
            raise NotImplementedError(f"carry_state not implemented for {backbone.family}")
        self.cur = {}
        self.nxt = {}
        self._off = False

    def reset(self):
        self.cur, self.nxt = {}, {}

    def kwargs(self):
        if self._off:
            return {}
        self.nxt = {}
        return {"hmt_state_in": dict(self.cur), "hmt_state_out": self.nxt}

    def advance(self):
        self.cur = self.nxt
        self.nxt = {}

    @contextlib.contextmanager
    def disabled(self):
        old = self._off
        self._off = True
        try:
            yield
        finally:
            self._off = old
