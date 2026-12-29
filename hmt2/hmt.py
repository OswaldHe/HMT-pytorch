"""Hierarchical Memory Transformer (HMT, arXiv:2405.06067) -- clean, GPU-resident re-implementation.

Per segment n (segment length L, k sensory tokens, m memory tokens):
  1. representation extraction  S_n = BBM([T || H_n[0:j] || T])[-1]          (j = summary_frac * L)
  2. memory recall              P_n = softmax((S_n Wq)(M_<n Wk)^T / sqrt(d_h)) M_<n   (N most recent memories)
  3. memory encoding            H   = BBM([P_n || H_{n-1}[L-k:L] || H_n || P_n])
  4. outputs                    logits from the H_n positions, M_n = H[-m:]  (pushed to the cache)
Segments are right-aligned over the prompt so that the question always sits in the final segment; answer tokens
(SFT samples) are appended to the final segment, exactly as at generation time.

v2 options (all off == the paper's algorithm):
  mem_norm      : RMS-normalise memory embeddings back to the embedding scale before re-injection
  num_mem > 1   : multi-token memory (recall works at segment granularity, values are m-token blocks)
  query_full    : summary query reads the whole segment instead of its first half
  carry_state   : carry recurrent (SSM / linear-attention) state across segments (hybrid / SSM backbones)
  recall_raw_topk / raw_* : hierarchical *episodic* recall -- the raw tokens of the top-k recalled past
                  segments are re-read in the final (query) segment (see hmt2/README.md)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class HMTConfig:
    segment_len: int = 2048
    num_mem: int = 1
    num_sensory: int = 32
    recall: bool = True
    recall_cache: int = 400
    recall_dim: int = 0          # 0 -> hidden size
    summary_frac: float = 0.5
    min_first_seg: int = 128     # a first (partial) segment shorter than this is merged into the next one
    # ---- v2 extensions ----
    mem_norm: bool = False
    query_full: bool = False
    carry_state: bool = False
    recall_raw_topk: int = 0     # number of raw past segments re-read at the query segment
    raw_chunk: int = 0           # granularity of raw recall units (0 -> segment_len)
    raw_loss_weight: float = 0.0 # weight of the auxiliary recall (retrieval) loss when supervision is available

    def to_dict(self):
        return asdict(self)


def segment_bounds(T: int, prompt_len: int, L: int, min_first: int = 128):
    """Right-aligned segmentation of [0, prompt_len); the last segment is extended to T (answer tokens)."""
    P = max(1, min(prompt_len, T))
    bounds = []
    end = P
    while end > 0:
        start = max(0, end - L)
        bounds.append([start, end])
        end = start
    bounds = bounds[::-1]
    if len(bounds) >= 2 and bounds[0][1] - bounds[0][0] < min_first:
        bounds[1][0] = bounds[0][0]
        bounds = bounds[1:]
    bounds[-1][1] = T
    return [tuple(b) for b in bounds]


# ----------------------------------------------------------------------------------------------
# memory-efficient shifted cross entropy (never materialises [T, V] logits for the whole sequence)
# ----------------------------------------------------------------------------------------------
def _ce_chunk(h, w, y):
    logits = F.linear(h, w).float()
    loss = F.cross_entropy(logits, y, reduction="sum")
    correct = (logits.argmax(-1) == y).sum()
    return loss, correct


def chunked_ce(hidden, labels, weight, chunk=4096):
    """hidden [N, d] already aligned with labels [N] (labels==-100 ignored). Returns (sum_loss, n_tok, n_correct)."""
    mask = labels != -100
    h = hidden[mask]
    y = labels[mask]
    n = y.numel()
    tot = hidden.new_zeros((), dtype=torch.float32)
    cor = torch.zeros((), device=hidden.device, dtype=torch.long)
    for i in range(0, n, chunk):
        l, c = checkpoint(_ce_chunk, h[i:i + chunk], weight, y[i:i + chunk], use_reentrant=False)
        tot = tot + l
        cor = cor + c
    return tot, n, cor


def shifted_lm_loss(H, labels, weight):
    """H [B,T,d] hidden states, labels [B,T] (labels[t] = token t or -100).  Per-sample mean, then batch mean."""
    B = H.shape[0]
    losses, ntok, ncor = [], 0, 0
    for b in range(B):
        l, n, c = chunked_ce(H[b, :-1], labels[b, 1:], weight)
        losses.append(l / max(n, 1))
        ntok += n
        ncor += int(c)
    return torch.stack(losses).mean(), ntok, ncor


# ----------------------------------------------------------------------------------------------
class HMT(nn.Module):
    def __init__(self, backbone, cfg: HMTConfig):
        super().__init__()
        self.bb = backbone
        self.cfg = cfg
        d = backbone.hidden_size
        self.d = d
        with torch.no_grad():
            std = backbone.embed_tokens.weight.float().std().item()
        self.emb_std = std
        m = max(cfg.num_mem, 1)
        self.mem_init = nn.Parameter(torch.randn(m, d) * std)
        if cfg.recall:
            dh = cfg.recall_dim or d
            self.dh = dh
            self.sum_prompt = nn.Parameter(torch.randn(1, d) * std)
            self.wq = nn.Linear(d, dh, bias=False)
            self.wk = nn.Linear(d, dh, bias=False)
        if cfg.mem_norm:
            self.mem_scale = nn.Parameter(torch.full((d,), std))
        if cfg.carry_state:
            from hmt2.state import StateCarrier
            self.carrier = StateCarrier(backbone)
        else:
            self.carrier = None

    # ------------------------------------------------------------------
    def hmt_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("bb.")]

    def _ckw(self):
        return self.carrier.kwargs() if self.carrier is not None else {}

    def mem_in(self, P):
        if self.cfg.mem_norm:
            return F.rms_norm(P.float(), (self.d,)).to(P.dtype) * self.mem_scale.to(P.dtype)
        return P

    def summarize(self, emb, bounds):
        """Batched representation extraction for the given segments.  Returns [B, n, d]."""
        B = emb.shape[0]
        L = self.cfg.segment_len
        if self.cfg.query_full:
            j = L
        else:
            j = max(1, int(round(L * self.cfg.summary_frac)))
        xs = []
        for (s, e) in bounds:
            jj = min(j, e - s)
            x = emb[:, s:s + jj]
            if jj < j:  # left pad with copies of the prompt (rare: only for very short segments)
                x = torch.cat([x.new_zeros(B, j - jj, x.shape[-1]), x], 1)
            xs.append(x)
        x = torch.stack(xs, 1).reshape(B * len(bounds), j, -1)
        T = self.sum_prompt.to(x.dtype).expand(x.shape[0], 1, -1)
        inp = torch.cat([T, x, T], 1)
        if self.carrier is not None:
            with self.carrier.disabled():
                h, _ = self.bb.hidden(inputs_embeds=inp)
        else:
            h, _ = self.bb.hidden(inputs_embeds=inp)
        return h[:, -1].reshape(B, len(bounds), -1)

    def recall_scores(self, S, cache):
        """S [B,d]; cache list of [B,m,d] -> logits [B,N]"""
        K = torch.stack([c.mean(1) for c in cache], 1)  # [B,N,d]
        q = self.wq(S.to(self.wq.weight.dtype))
        k = self.wk(K.to(self.wk.weight.dtype))
        return torch.einsum("bh,bnh->bn", q, k).float() / math.sqrt(self.dh)

    def recall(self, S, cache):
        logits = self.recall_scores(S, cache)
        att = logits.softmax(-1)
        V = torch.stack(cache, 1)  # [B,N,m,d]
        P = torch.einsum("bn,bnmd->bmd", att.to(V.dtype), V)
        return P, logits

    # ------------------------------------------------------------------
    def _segment_inputs(self, emb, bounds, i, P, raw_prefix=None, trailing=True):
        cfg = self.cfg
        s, e = bounds[i]
        parts = []
        P_in = P if i == 0 else self.mem_in(P)
        if cfg.num_mem > 0:
            parts.append(P_in.to(emb.dtype))
        n_raw = 0
        if raw_prefix is not None:
            parts.append(raw_prefix)
            n_raw = raw_prefix.shape[1]
        k = cfg.num_sensory if i > 0 else 0
        k = min(k, s)
        if k > 0:
            parts.append(emb[:, s - k:s])
        parts.append(emb[:, s:e])
        if cfg.num_mem > 0 and trailing:
            parts.append(P_in.to(emb.dtype))
        pre = (cfg.num_mem if cfg.num_mem > 0 else 0) + n_raw + k
        return torch.cat(parts, 1), pre

    def forward(self, input_ids, labels, prompt_len=None, recall_target=None):
        """input_ids/labels [B,T] (B samples must share the segmentation).  recall_target: optional [B] index of the
        past segment that holds the evidence for the final answer (synthetic tasks) -> auxiliary recall loss."""
        cfg = self.cfg
        B, T = input_ids.shape
        bounds = segment_bounds(T, prompt_len if prompt_len is not None else T, cfg.segment_len, cfg.min_first_seg)
        n_seg = len(bounds)
        emb = self.bb.embed(input_ids)
        m = max(cfg.num_mem, 1)
        S = None
        if cfg.recall and n_seg > 1:
            S = self.summarize(emb, bounds[1:])
        if self.carrier is not None:
            self.carrier.reset()
        cache, hid = [], []
        aux = {}
        last_logits = None
        for i, (s, e) in enumerate(bounds):
            if i == 0 or (not cfg.recall and cfg.num_mem > 0 and not cache):
                P = self.mem_init.to(emb.dtype)[None].expand(B, -1, -1)
            elif cfg.recall:
                P, last_logits = self.recall(S[:, i - 1], cache)
            else:
                P = cache[-1]
            raw_prefix = None
            if cfg.recall_raw_topk > 0 and i == n_seg - 1 and i > 0:
                raw_prefix, aux = self._raw_recall(emb, bounds, i, S, cache, last_logits, recall_target)
            last = i == n_seg - 1
            inp, pre = self._segment_inputs(emb, bounds, i, P, raw_prefix, trailing=not last)
            h, _ = self.bb.hidden(inputs_embeds=inp, **self._ckw())
            hid.append(h[:, pre:pre + (e - s)])
            if not last and cfg.num_mem > 0:
                M = h[:, -m:]
                cache.append(M)
                if len(cache) > cfg.recall_cache:
                    cache.pop(0)
            if self.carrier is not None and not last:
                self.carrier.advance()
        H = torch.cat(hid, 1)
        loss, ntok, ncor = shifted_lm_loss(H, labels, self.bb.lm_head.weight)
        out = {"lm_loss": loss.detach(), "ntok": ntok, "ncor": ncor, "n_seg": n_seg}
        if cfg.recall and recall_target is not None and last_logits is not None and n_seg > 1:
            # supervised recall of the evidence segment (only when the target is a cached segment)
            valid = (recall_target >= 0) & (recall_target < last_logits.shape[1])
            if valid.any():
                rl = F.cross_entropy(last_logits[valid], recall_target[valid])
                out["recall_loss"] = rl.detach()
                out["recall_acc"] = (last_logits[valid].argmax(-1) == recall_target[valid]).float().mean().detach()
                if cfg.raw_loss_weight > 0:
                    loss = loss + cfg.raw_loss_weight * rl
        out.update({k: v for k, v in aux.items()})
        out["loss"] = loss
        return out

    # ------------------------------------------------------------------
    def _raw_recall(self, emb, bounds, i, S, cache, logits, recall_target=None):
        """Episodic recall: pick the top-k past segments by recall score and re-read their raw tokens."""
        cfg = self.cfg
        n_cached = len(cache)
        offset = i - n_cached  # cache[j] belongs to segment offset + j
        if logits is None:
            logits = self.recall_scores(S[:, i - 1], cache)
        k = min(cfg.recall_raw_topk, n_cached)
        top = logits.topk(k, dim=-1).indices  # [B,k]
        if self.training and recall_target is not None:
            # teacher forcing of the evidence segment during training (scheduled by the trainer if desired)
            pass
        segs = sorted(set((offset + top[0]).tolist()))
        segs = [sg for sg in segs if sg < i]
        pieces = [emb[:, bounds[sg][0]:bounds[sg][1]] for sg in segs]
        raw = torch.cat(pieces, 1) if pieces else None
        return raw, {"raw_segs": segs}

    # ------------------------------------------------------------------
    @torch.no_grad()
    def prefill(self, input_ids):
        """Run all but the last segment; return the state needed to process the final segment + decode."""
        cfg = self.cfg
        B, T = input_ids.shape
        bounds = segment_bounds(T, T, cfg.segment_len, cfg.min_first_seg)
        n_seg = len(bounds)
        emb = self.bb.embed(input_ids)
        m = max(cfg.num_mem, 1)
        if self.carrier is not None:
            self.carrier.reset()
        cache = []
        S_all = None
        if cfg.recall and n_seg > 1:
            # summaries in mini-batches to bound memory at very long contexts
            S_list = []
            for a in range(1, n_seg, 16):
                S_list.append(self.summarize(emb, bounds[a:min(n_seg, a + 16)]))
            S_all = torch.cat(S_list, 1)
        last_logits = None
        for i in range(n_seg - 1):
            if i == 0:
                P = self.mem_init.to(emb.dtype)[None].expand(B, -1, -1)
            elif cfg.recall:
                P, last_logits = self.recall(S_all[:, i - 1], cache)
            else:
                P = cache[-1]
            inp, pre = self._segment_inputs(emb, bounds, i, P)
            h, _ = self.bb.hidden(inputs_embeds=inp, **self._ckw())
            cache.append(h[:, -m:])
            if len(cache) > cfg.recall_cache:
                cache.pop(0)
            if self.carrier is not None:
                self.carrier.advance()
        i = n_seg - 1
        if i == 0:
            P = self.mem_init.to(emb.dtype)[None].expand(B, -1, -1)
        elif cfg.recall:
            P, last_logits = self.recall(S_all[:, i - 1], cache)
        else:
            P = cache[-1]
        raw_prefix, aux = None, {}
        if cfg.recall_raw_topk > 0 and i > 0:
            raw_prefix, aux = self._raw_recall(emb, bounds, i, S_all, cache, last_logits)
        inp, pre = self._segment_inputs(emb, bounds, i, P, raw_prefix, trailing=False)
        return inp, aux
