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
import os

import torch
import torch.nn.functional as F


def _qwen35_gdn_forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
    st_in = kwargs.pop("hmt_state_in", None)
    st_out = kwargs.pop("hmt_state_out", None)
    wm = kwargs.pop("hmt_write_mask", None)   # [B,T] 1 = token writes into the recurrent state, 0 = read-only
    tail = kwargs.pop("hmt_tail", 0)          # trailing read-only positions (conv state comes from before them)
    if st_in is None and st_out is None:
        return self._hmt_orig_forward(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    if attention_mask is not None and attention_mask.dim() == 2:
        hidden_states = hidden_states * attention_mask[:, -hidden_states.shape[1]:, None].to(hidden_states.dtype)
        wm = attention_mask[:, -hidden_states.shape[1]:].to(hidden_states.dtype) * (wm if wm is not None else 1.0)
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
    end = x.shape[-1] - tail
    new_conv = x[..., end - (K - 1):end].clone()  # copy: a view would keep the whole segment's conv input alive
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
    if wm is not None:  # read-only positions: no write (beta=0) and no decay (g=0)
        beta = beta * wm[..., None].to(beta.dtype)
        g = g * wm[..., None].to(g.dtype)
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


class _LayerCache:
    """Duck-typed one-layer cache for fla / ComplexKDA layers: serves the carried state, captures the new one."""

    def __init__(self, layer_idx, state):
        self.layer_idx = layer_idx
        self.state = state
        self.new = None

    def __len__(self):
        return self.layer_idx + 1 if self.state is not None else 0

    def __getitem__(self, idx):
        return self.state

    def get(self, idx, default=None):
        return self.state if self.state is not None else default

    def get_seq_length(self, *a, **k):
        return 0

    def update(self, layer_idx=None, recurrent_state=None, conv_state=None, attn_state=None, ffn_state=None,
               offset=1, **kw):
        self.new = {"recurrent_state": recurrent_state, "conv_state": conv_state, "attn_state": attn_state,
                    "ffn_state": ffn_state}
        return self.new

    def update_recurrent(self, layer_idx=None, recurrent_state=None, conv_state=None, state_v_first=False, offset=1,
                         **kw):
        self.new = {"recurrent_state": recurrent_state, "conv_state": conv_state, "state_v_first": state_v_first}
        return self.new


_OWN_STATES = os.environ.get("HMT_NO_STATE_CLONE", "0") != "1"  # env switch only for the A/B equivalence test


def _own(x):
    """Own copies of the carried-state tensors (clone is differentiable and value-identical). Hypothesis was that
    conv-state views pin each segment's q/k/v projections; the A/B test (tests/test_state_clone_equiv.py, 2026-12-31)
    showed identical loss/grads AND identical peak memory, so views were not the cause. Kept as a harmless safeguard."""
    if torch.is_tensor(x):
        return x.clone()
    if isinstance(x, (tuple, list)):
        return type(x)(_own(y) for y in x)
    if isinstance(x, dict):
        return {k: _own(v) for k, v in x.items()}
    return x


# Nested (reentrant) checkpoint of the fla token mixer during HMT training. Memory only: the math is unchanged.
# Why: the decoder block is already checkpointed (non-reentrant), but in backward a recomputed block keeps its token
# mixer's recomputed activations until that mixer's backward node runs, and with the carried state (BPTT across
# segments) those nodes wait for the state gradient of later segments, so recomputed mixers of ~3 backbone calls x 24
# layers were live at once (15.9 of 23.7 GiB at the peak, GKA 11.7K tokens; tests/profile_hmt_mem.py). A reentrant
# checkpoint stores only the mixer inputs and recomputes + back-propagates the mixer in one step. Cost: one extra mixer
# forward per layer in backward. Carried-state tensors are passed positionally so their gradients flow (BPTT intact).
MIXER_CKPT = os.environ.get("HMT_MIXER_CKPT", "0") == "1"


def _mixer_ckpt_forward(self, hidden_states, prev, wm, attention_mask, output_attentions, kwargs):
    from torch.utils._pytree import tree_flatten, tree_unflatten
    from torch.utils.checkpoint import checkpoint
    for k, v in kwargs.items():
        assert not (torch.is_tensor(v) and v.requires_grad), f"mixer checkpoint: kwarg {k} requires grad"
    leaves, spec = tree_flatten(prev)
    tidx = [i for i, x in enumerate(leaves) if torch.is_tensor(x)]
    box = {}

    def run(h, *ts):
        lv = list(leaves)
        for i, t in zip(tidx, ts):
            lv[i] = t
        c = _LayerCache(self.layer_idx, tree_unflatten(lv, spec) if prev is not None else None)
        self._hmt_wm = wm
        try:
            out = self._hmt_orig_forward(h, attention_mask=attention_mask, past_key_values=c, use_cache=True,
                                         output_attentions=output_attentions, **kwargs)
        finally:
            self._hmt_wm = None
        nl, nspec = tree_flatten(_own(c.new))
        box["leaves"], box["spec"] = nl, nspec
        return (out[0],) + tuple(x for x in nl if torch.is_tensor(x))

    res = checkpoint(run, hidden_states, *[leaves[i] for i in tidx], use_reentrant=True)
    it = iter(res[1:])
    new = tree_unflatten([next(it) if torch.is_tensor(x) else x for x in box["leaves"]], box["spec"])
    return res[0], new


def _fla_layer_forward(self, hidden_states, attention_mask=None, past_key_values=None, use_cache=False,
                       output_attentions=False, **kwargs):
    st_in = kwargs.pop("hmt_state_in", None)
    st_out = kwargs.pop("hmt_state_out", None)
    wm = kwargs.pop("hmt_write_mask", None)
    kwargs.pop("hmt_tail", None)
    if st_in is None and st_out is None:
        return self._hmt_orig_forward(hidden_states, attention_mask=attention_mask, past_key_values=past_key_values,
                                      use_cache=use_cache, output_attentions=output_attentions, **kwargs)
    prev = st_in.get(self.layer_idx) if st_in else None
    if MIXER_CKPT and self.training and torch.is_grad_enabled() and hidden_states.requires_grad:
        o, new = _mixer_ckpt_forward(self, hidden_states, prev, wm, attention_mask, output_attentions, kwargs)
        if st_out is not None:
            st_out[self.layer_idx] = new
        return o, None, past_key_values
    c = _LayerCache(self.layer_idx, prev)
    self._hmt_wm = wm  # read by the write/decay projection hooks (set again on checkpoint recompute)
    try:
        out = self._hmt_orig_forward(hidden_states, attention_mask=attention_mask, past_key_values=c, use_cache=True,
                                     output_attentions=output_attentions, **kwargs)
    finally:
        self._hmt_wm = None
    if st_out is not None:
        st_out[self.layer_idx] = _own(c.new) if _OWN_STATES else c.new
    return out[0], out[1], past_key_values


def _readonly_hook(layer):
    """Forward hook on a write-strength (b_proj) or decay (a_proj / f_proj) projection: at read-only positions the
    pre-activation is pushed to -1e4, i.e. beta = sigmoid(.) -> 0 (no write) and decay -> 0 (state kept)."""
    def hook(module, inp, out):
        wm = getattr(layer, "_hmt_wm", None)
        if wm is None or out.dim() != 3 or out.shape[1] != wm.shape[1]:
            return out
        return out.masked_fill((wm == 0)[..., None], -1e4)
    return hook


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
            # fla models (GatedDeltaNet / GKA / ...) and ComplexKDA: patch every token-mixing layer with a layer_idx
            for blk in backbone.decoder.layers:
                mod = getattr(blk, "attn", None)
                if mod is None or getattr(mod, "layer_idx", None) is None:
                    raise NotImplementedError(f"carry_state: no recurrent `attn` layer in {type(blk).__name__}")
                if not hasattr(mod, "_hmt_orig_forward"):
                    mod._hmt_orig_forward = mod.forward
                    mod.forward = _fla_layer_forward.__get__(mod)
                    mod._hmt_wm = None
                    for pn in ("b_proj", "a_proj", "f_proj"):
                        sub = getattr(mod, pn, None)
                        if isinstance(sub, torch.nn.Module):
                            sub.register_forward_hook(_readonly_hook(mod))
                self.layers.append(mod)
        self.cur = {}
        self.nxt = {}
        self._off = False

    def reset(self):
        self.cur, self.nxt = {}, {}

    def kwargs(self, write_mask=None, tail=0):
        if self._off:
            return {}
        self.nxt = {}
        kw = {"hmt_state_in": dict(self.cur), "hmt_state_out": self.nxt}
        if write_mask is not None:
            kw["hmt_write_mask"] = write_mask
            kw["hmt_tail"] = tail
        return kw

    def make_cache(self):
        """A model cache pre-filled with the carried recurrent states (for decoding the final segment)."""
        fam = self.bb.family
        if not self.cur:
            return None
        if fam == "fla":
            from fla.models.utils import Cache
            c = Cache()
            for idx in sorted(self.cur):
                st = self.cur[idx]
                c.update(recurrent_state=st["recurrent_state"], conv_state=st["conv_state"], layer_idx=idx, offset=0)
            return c
        if fam == "complex_kda":
            import sys
            mod = sys.modules[type(self.bb.lm).__module__]
            c = mod.ComplexKDACache()
            for idx in sorted(self.cur):
                st = self.cur[idx]
                c.update_recurrent(idx, recurrent_state=st["recurrent_state"], conv_state=st["conv_state"],
                                   state_v_first=st.get("state_v_first", False), offset=0)
            return c
        if fam == "qwen3_5":
            import torch.nn.functional as F
            # build a correctly-structured hybrid cache with a 1-token dummy pass, then overwrite the recurrent layers
            # and empty the attention layers (the final segment attends only to itself)
            dev = self.bb.embed_tokens.weight.device
            some = next(iter(self.cur.values()))
            B = some[1].shape[0]
            with torch.no_grad():
                _, c = self.bb.hidden(input_ids=torch.zeros(B, 1, dtype=torch.long, device=dev), use_cache=True)
            for li, L in enumerate(c.layers):
                if hasattr(L, "recurrent_states"):
                    conv, rec = self.cur[li]
                    L.conv_states[0] = F.pad(conv, (L.conv_states[0].shape[-1] - conv.shape[-1], 0)).to(L.conv_states[0].dtype)
                    L.recurrent_states[0] = rec.to(L.recurrent_states[0].dtype)
                    if torch.is_tensor(getattr(L, "cumulative_length_linear", None)):
                        L.cumulative_length_linear = torch.zeros_like(L.cumulative_length_linear)
                else:
                    L.keys = L.keys[:, :, :0]
                    L.values = L.values[:, :, :0]
            return c
        raise NotImplementedError(f"make_cache for {fam}")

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
