"""Hierarchical Memory Transformer (HMT, arXiv:2405.06067) -- clean, GPU-resident re-implementation + v2 extensions.

Per segment n (segment length L, k sensory tokens, m memory tokens):
  1. representation extraction  S_n = BBM([T || H_n[0:j] || T])[-1]          (j = summary_frac * L)
  2. memory recall              P_n = softmax((S_n Wq)(M_<n Wk)^T / sqrt(d_h)) M_<n   (N most recent memories)
  3. memory encoding            H   = BBM([P_n || H_{n-1}[L-k:L] || H_n || P_n])
  4. outputs                    logits from the H_n positions, M_n = H[-m:]  (pushed to the cache)
Segments are right-aligned over the prompt so that the question always sits in the final segment; answer tokens
(SFT samples) are appended to the final segment, exactly as at generation time.

v2 options (all off == the paper's algorithm):
  mem_norm       : RMS-normalise memory embeddings back to the embedding scale before re-injection
  num_mem > 1    : multi-token memory (recall works at segment granularity, values are m-token blocks)
  query_full     : the final (query) segment's summary reads the whole segment (it contains the question)
  carry_state    : carry recurrent (linear-attention / SSM) state across segments (hmt2/state.py)
  episodic_topk  : episodic recall.  Every past token t gets a key k_t = E_k h_t (h_t its hidden state from the
                   memory-cell pass).  The query segment's summary gives q = E_q S.  Past chunks of `episodic_chunk`
                   tokens are scored by max_t q.k_t and the raw tokens of the top-k chunks are re-read in the query
                   segment: [P || sep c_1 || ... || sep c_k || sensory || H_n].  Trained with a supervised retrieval
                   loss on samples with known evidence (synthetic) and scheduled teacher forcing of the evidence chunk.
"""
from __future__ import annotations

import contextlib
import math
import random
import time
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

PROF = None  # {phase: [seconds, calls]} while train.py --profile_step times one step (synchronising timers); else off


@contextlib.contextmanager
def _ph(name):
    if PROF is None:
        yield
        return
    torch.cuda.synchronize()
    t = time.time()
    try:
        yield
    finally:
        torch.cuda.synchronize()
        r = PROF.setdefault(name, [0.0, 0])
        r[0] += time.time() - t
        r[1] += 1


@dataclass
class HMTConfig:
    segment_len: int = 2048
    num_mem: int = 1
    num_sensory: int = 32
    recall: bool = True
    recall_cache: int = 400
    recall_dim: int = 0          # 0 -> hidden size
    summary_frac: float = 0.5
    summary_grad: bool = True    # False: the representation-extraction pass runs without autograd (training speed:
                                 # no backward / recompute over the summary tokens; S still trains Wq / Wk). Inference
                                 # is unaffected (it never builds a graph).
    min_first_seg: int = 128     # a first (partial) segment shorter than this is merged into the next one
    # ---- v2 extensions ----
    mem_norm: bool = False
    recall_norm: bool = False    # cosine-similarity recall scores with a learnable temperature
    query_full: bool = False
    carry_state: bool = False
    carry_clean: bool = False    # with carry_state: memory / sensory positions are read-only for recurrent layers
    episodic_topk: int = 0
    episodic_chunk: int = 128
    episodic_dim: int = 256
    episodic_heads: int = 1      # query/key heads; a chunk's score is the max over heads and its tokens
    episodic_neighbors: int = 0  # also re-read the next n chunks after each selected chunk (needles across boundaries)
    episodic_prev: int = 0       # also re-read the previous n chunks (context that precedes a match, e.g. its header)
    fit_len: int = 0             # inference only: a prompt of <= fit_len tokens is read as ONE segment (exact attention,
                                 # no compression). Budget-neutral when fit_len <= the final segment's normal attention
                                 # context (segment_len + re-read tokens + memory). 0 = off (v2.2 behaviour).
    episodic_merge: bool = False # contiguous selected chunks form one span with a single separator
    episodic_budget: int = 0     # >0: memory-matched re-read (v2.5). Seeds are taken in score order, each with its
                                 # neighbours / prev chunks, until the final pass's KV (memory + re-read chunks with one
                                 # separator each + sensory + final-segment prompt tokens) plus the probe key index, the
                                 # probe queries and the memory cache reach episodic_budget tokens of attention KV (bytes
                                 # of this backbone's full-attention layers). 6144 = the state of SWA-6K, so HMT's state
                                 # <= SWA-6K's at every length by construction, independent of the text. episodic_topk
                                 # is then only the on/off switch. v2.2 instead takes ceil(topk / (1 + nb + pv)) seeds,
                                 # whose union shrinks when selections are adjacent (12..24 chunks at topk 24).
    episodic_attn: int = 0       # >0: select chunks with the backbone's own q/k (last n attention layers), see probe.py
    episodic_attn_q: int = 64    # queries = last n prompt tokens
    episodic_attn_ctx: int = 512 # context of the query probe pass
    episodic_place: str = "front"  # "front": re-read spans after the memory prompt; "before_query": just before the
                                   # last episodic_attn_q prompt tokens (recency for recurrent readers)
    episodic_attn_heads: str = ""  # optional "layer:kvhead,..." subset of probe heads (chosen on training data)
    episodic_attn_int8: bool = False  # store probe keys as int8 (per-token-head scale)
    episodic_tf: float = 0.5     # teacher-forcing probability of the evidence chunk (training only)
    episodic_loss: float = 1.0   # weight of the supervised retrieval loss
    recall_loss: float = 0.0     # weight of a supervised loss on the soft (segment-level) recall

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
class LazyEmb:
    """Embeds token slices on demand (inference): HMT never needs the whole prompt's embeddings at once, only
    token ids (4 B/token) are kept for sensory memory and episodic re-reading."""

    def __init__(self, bb, ids):
        self.bb, self.ids = bb, ids
        w = bb.embed_tokens.weight
        self.dtype, self.device = w.dtype, w.device
        self.shape = (ids.shape[0], ids.shape[1], w.shape[1])

    def __getitem__(self, idx):
        return self.bb.embed(self.ids[idx])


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
            if cfg.recall_norm:
                self.recall_logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        if cfg.mem_norm:
            self.mem_scale = nn.Parameter(torch.full((d,), std))
        if cfg.episodic_topk > 0:
            assert cfg.recall, "episodic recall uses the summary query"
            de = cfg.episodic_dim * cfg.episodic_heads
            self.eq = nn.Linear(d, de, bias=False)
            self.ek = nn.Linear(d, de, bias=False)
            self.ep_sep = nn.Parameter(torch.randn(1, d) * std)
            self.ep_logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.probe = None
        if cfg.episodic_attn > 0:
            from hmt2.probe import AttnProbe
            self.probe = AttnProbe(backbone, cfg.episodic_attn, heads=cfg.episodic_attn_heads,
                                   int8=cfg.episodic_attn_int8)
        self.carrier = None
        if cfg.carry_state:
            from hmt2.state import StateCarrier
            self.carrier = StateCarrier(backbone)

    # ------------------------------------------------------------------
    def hmt_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("bb.")]

    def _ckw(self, inp=None, pre=0, last=False):
        if self.carrier is None:
            return {}
        cfg = self.cfg
        if cfg.carry_clean and inp is not None and not last:
            B, T = inp.shape[0], inp.shape[1]
            tail = cfg.num_mem if cfg.num_mem > 0 else 0
            wm = torch.ones(B, T, device=inp.device, dtype=inp.dtype)
            wm[:, :pre] = 0
            if tail:
                wm[:, T - tail:] = 0
            return self.carrier.kwargs(write_mask=wm, tail=tail)
        return self.carrier.kwargs()

    def mem_in(self, P):
        if self.cfg.mem_norm:
            return F.rms_norm(P.float(), (self.d,)).to(P.dtype) * self.mem_scale.to(P.dtype)
        return P

    def summarize(self, emb, bounds, j):
        """Batched representation extraction over the first j tokens of each segment.  Returns [B, n, d]."""
        B = emb.shape[0]
        xs = []
        for (s, e) in bounds:
            jj = min(j, e - s)
            x = emb[:, s:s + jj]
            if jj < j:
                x = torch.cat([x.new_zeros(B, j - jj, x.shape[-1]), x], 1)
            xs.append(x)
        x = torch.stack(xs, 1).reshape(B * len(bounds), j, -1)
        T = self.sum_prompt.to(x.dtype).expand(x.shape[0], 1, -1)
        h, _ = self.bb.hidden(inputs_embeds=torch.cat([T, x, T], 1))
        return h[:, -1].reshape(B, len(bounds), -1)

    def summaries(self, emb, bounds, mb=16):
        """Queries for segments 1..n-1 (index i-1).  The final segment optionally uses the full segment."""
        cfg = self.cfg
        n = len(bounds)
        if not cfg.recall or n < 2:
            return None
        L = cfg.segment_len
        j_half = max(1, int(round(L * cfg.summary_frac)))
        mids = bounds[1:-1] if cfg.query_full else bounds[1:]
        out = []
        with contextlib.nullcontext() if cfg.summary_grad else torch.no_grad():
            for a in range(0, len(mids), mb):
                out.append(self.summarize(emb, mids[a:a + mb], j_half))
            if cfg.query_full:
                s, e = bounds[-1]
                out.append(self.summarize(emb, [bounds[-1]], min(L, e - s)))
        return torch.cat(out, 1)

    def recall_scores(self, S, cache):
        K = torch.stack([c.mean(1) for c in cache], 1)  # [B,N,d]
        q = self.wq(S.to(self.wq.weight.dtype))
        k = self.wk(K.to(self.wk.weight.dtype))
        if self.cfg.recall_norm:
            q, k = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1)
            return torch.einsum("bh,bnh->bn", q, k) * self.recall_logit_scale.exp().clamp(max=100.0)
        return torch.einsum("bh,bnh->bn", q, k).float() / math.sqrt(self.dh)

    def recall(self, S, cache):
        logits = self.recall_scores(S, cache)
        att = logits.softmax(-1)
        V = torch.stack(cache, 1)  # [B,N,m,d]
        P = torch.einsum("bn,bnmd->bmd", att.to(V.dtype), V)
        return P, logits

    # ------------------------------------------------------------------
    def probe_queries(self, emb, p_end):
        cfg = self.cfg
        a = max(0, p_end - cfg.episodic_attn_ctx)
        with torch.no_grad():
            self.probe.buf = {}
            self.probe.mode = "q"
            try:
                # recurrent (fla) layers fuse their q/k/v convs when running cache-less -> use a cache so the
                # per-projection convs (and the probe hooks) run
                self.bb.hidden(inputs_embeds=emb[:, a:p_end], use_cache=self.bb.family != "qwen3_5")
            finally:
                self.probe.mode = None
        missing = [li for li in range(self.probe.n) if li not in self.probe.buf]
        assert not missing, f"probe captured no queries for layers {missing}"
        # compact copies of the last n queries, then drop the capture buffers (the whole probe pass's q of every probe
        # layer: 33.6 MB at 4B) -- views would pin them until the next call, i.e. through decoding (found 2027-01-02
        # by state_breakdown.py; memory only, identical scores and outputs)
        Qs = [self.probe.buf[li][0, -cfg.episodic_attn_q:].clone() for li in range(self.probe.n)]
        self.probe.buf = {}
        return Qs

    def episodic(self, emb, S_last, keys, s_last, evidence=None, p_end=None, akeys=None, fixed_tokens=0, mem_bytes=0):
        """keys: [B, s_last, de] token keys of all past tokens.  Returns (raw_prefix, aux, loss)."""
        cfg = self.cfg
        B = emb.shape[0]
        c = cfg.episodic_chunk
        n_ch = (s_last + c - 1) // c
        ch = None
        if keys is not None:
            nh = cfg.episodic_heads
            q = self.eq(S_last.to(self.eq.weight.dtype)).float()
            q = F.normalize(q.view(B, nh, -1), dim=-1)  # [B,h,de]
            kn = F.normalize(keys.float().view(B, keys.shape[1], nh, -1), dim=-1)  # [B,T,h,de]
            sc = torch.einsum("bhe,bthe->bth", q, kn).amax(-1) * self.ep_logit_scale.exp().clamp(max=100.0)
            pad = n_ch * c - s_last
            if pad:
                sc = F.pad(sc, (0, pad), value=float("-inf"))
            ch = sc.view(B, n_ch, c).max(-1).values  # [B, n_ch]
        sel = ch
        Qs = None
        if self.probe is not None and akeys is not None:
            pe = p_end if p_end is not None else emb.shape[1]
            with torch.no_grad():
                Qs = self.probe_queries(emb, pe)
                sel = self.probe.chunk_scores(akeys, Qs, c)[None]
                if getattr(self.probe, "keep_last", False):
                    self.probe.last = (akeys, Qs)  # for analysis scripts (references only)
        aux, loss = {}, None
        tgt = []
        if evidence is not None:
            tgt = sorted(set(int(p) // c for p in evidence if 0 <= int(p) < s_last))
            if tgt and ch is not None:
                lp = ch.log_softmax(-1)
                loss = -lp[0, tgt].mean()
                aux["ep_loss"] = loss.detach()
        nb, pv = cfg.episodic_neighbors, cfg.episodic_prev
        if cfg.episodic_budget > 0:
            top = self._budget_select(sel[0][:n_ch], n_ch, s_last, tgt, fixed_tokens, mem_bytes, akeys, Qs, aux)
            aux["ep_chunks"] = top
            return self._reread(emb, top, s_last), aux, loss
        k = min(max(1, -(-cfg.episodic_topk // (1 + nb + pv))), n_ch)  # seeds; neighbours fill the rest of the budget
        top = sel[0][:n_ch].topk(k).indices.tolist()
        if tgt:
            aux["ep_hit"] = torch.tensor(float(all(t in top for t in tgt)), device=emb.device)
            if sel is not ch and ch is not None:
                dtop = ch[0].topk(k).indices.tolist()
                aux["dense_hit"] = torch.tensor(float(all(t in dtop for t in tgt)), device=emb.device)
            if self.training and random.random() < cfg.episodic_tf:
                for t in tgt:
                    if t not in top:
                        top = top[:-1] if len(top) >= k else top
                        top = [t] + top
        if nb > 0 or pv > 0:
            top = top + [t + j for t in top for j in range(1, nb + 1) if t + j < n_ch] \
                + [t - j for t in top for j in range(1, pv + 1) if t - j >= 0]
        top = sorted(set(top))
        aux["ep_chunks"] = top
        return self._reread(emb, top, s_last), aux, loss

    def _kv_bytes_per_token(self):
        """Bytes of attention KV one token occupies in this backbone's cache (full-attention layers only)."""
        if getattr(self, "_kvb", None) is None:
            kvb = 0
            for mod in self.bb.lm.modules():
                if type(mod).__name__ == "Qwen3_5Attention":
                    tc = getattr(mod.config, "text_config", mod.config)
                    kvb += 2 * tc.num_key_value_heads * mod.head_dim * self.bb.embed_tokens.weight.element_size()
            self._kvb = kvb
        return self._kvb

    @staticmethod
    def _nbytes(x):
        if x is None:
            return 0
        if isinstance(x, (list, tuple)):
            return sum(HMT._nbytes(y) for y in x)
        return x.numel() * x.element_size()

    def _budget_select(self, sc, n_ch, s_last, tgt, fixed_tokens, mem_bytes, akeys, Qs, aux):
        """Memory-matched chunk selection (episodic_budget): greedy in score order under a byte budget."""
        cfg = self.cfg
        c, nb, pv = cfg.episodic_chunk, cfg.episodic_neighbors, cfg.episodic_prev
        kvb = self._kv_bytes_per_token()
        assert kvb > 0, "episodic_budget needs a backbone with attention KV (hybrid / transformer)"
        over = self._nbytes(akeys) + self._nbytes(Qs) + mem_bytes  # index + queries + memory cache, in KV tokens
        left0 = cfg.episodic_budget - fixed_tokens - -(-over // kvb) - 1  # 1 = the separator re-read even if empty

        def fill(order):
            left, chosen = left0, set()
            for t in order:
                if left < 2:
                    break
                new = [t] + [t + j for j in range(1, nb + 1) if t + j < n_ch] + \
                    [t - j for j in range(1, pv + 1) if t - j >= 0]
                new = [x for x in dict.fromkeys(new) if x not in chosen]
                cost = sum(min(c, s_last - x * c) + 1 for x in new)  # tokens + one separator per chunk (upper bound)
                if new and cost <= left:
                    chosen.update(new)
                    left -= cost
            return chosen

        order = sc.argsort(descending=True).tolist()
        chosen = fill(order)
        if tgt:
            aux["ep_hit"] = torch.tensor(float(all(t in chosen for t in tgt)), device=sc.device)
            if self.training and random.random() < cfg.episodic_tf:
                chosen = fill(list(tgt) + [t for t in order if t not in tgt])
        aux["ep_budget_tok"] = torch.tensor(float(left0), device=sc.device)
        aux["ep_n"] = torch.tensor(float(len(chosen)), device=sc.device)
        return sorted(chosen)

    def _reread(self, emb, top, s_last):
        cfg = self.cfg
        B = emb.shape[0]
        c = cfg.episodic_chunk
        sep = self.ep_sep.to(emb.dtype)[None].expand(B, 1, -1)
        if not top:
            return sep
        pieces = []
        if cfg.episodic_merge:
            runs, cur = [], [top[0]]
            for t in top[1:]:
                if t == cur[-1] + 1:
                    cur.append(t)
                else:
                    runs.append(cur)
                    cur = [t]
            runs.append(cur)
            for r in runs:
                pieces += [sep, emb[:, r[0] * c:min((r[-1] + 1) * c, s_last)]]
        else:
            for t in top:
                pieces += [sep, emb[:, t * c:min((t + 1) * c, s_last)]]
        return torch.cat(pieces, 1)

    # ------------------------------------------------------------------
    def _segment_inputs(self, emb, bounds, i, P, raw_prefix=None, trailing=True, p_end=None, with_gap=False):
        """Returns (inputs_embeds, pre[, gap]); gap = (offset within the segment tokens, length) of re-read spans that
        were inserted *inside* the segment (episodic_place="before_query"), else None."""
        cfg = self.cfg
        s, e = bounds[i]
        parts = []
        P_in = P if i == 0 else self.mem_in(P)
        if cfg.num_mem > 0:
            parts.append(P_in.to(emb.dtype))
        inside = raw_prefix is not None and cfg.episodic_place == "before_query" and p_end is not None
        n_raw = 0
        if raw_prefix is not None and not inside:
            parts.append(raw_prefix)
            n_raw = raw_prefix.shape[1]
        k = min(cfg.num_sensory if i > 0 else 0, s)
        if k > 0:
            parts.append(emb[:, s - k:s])
        gap = None
        if inside:
            sp = min(max(s, p_end - cfg.episodic_attn_q), e)
            parts += [emb[:, s:sp], raw_prefix, emb[:, sp:e]]
            gap = (sp - s, raw_prefix.shape[1])
        else:
            parts.append(emb[:, s:e])
        if cfg.num_mem > 0 and trailing:
            parts.append(P_in.to(emb.dtype))
        pre = (cfg.num_mem if cfg.num_mem > 0 else 0) + n_raw + k
        if with_gap:
            return torch.cat(parts, 1), pre, gap
        return torch.cat(parts, 1), pre

    @staticmethod
    def _seg_hidden(h, pre, n, gap):
        if gap is None:
            return h[:, pre:pre + n]
        a, g = gap
        return torch.cat([h[:, pre:pre + a], h[:, pre + a + g:pre + g + n]], 1)

    def _need_dense_keys(self):
        cfg = self.cfg
        return cfg.episodic_topk > 0 and (self.probe is None or (self.training and cfg.episodic_loss > 0))

    def _memory_for(self, i, B, emb, S, cache):
        cfg = self.cfg
        if i == 0 or cfg.num_mem <= 0 or not cache:
            return self.mem_init.to(emb.dtype)[None].expand(B, -1, -1), None
        if cfg.recall:
            return self.recall(S[:, i - 1], cache)
        return cache[-1], None

    def _run(self, emb, bounds, evidence=None, rec_target=None, final=True, p_end=None):
        """Shared segment loop.  final=True processes the final segment (training); otherwise returns its input."""
        cfg = self.cfg
        B = emb.shape[0]
        n_seg = len(bounds)
        m = max(cfg.num_mem, 1)
        with _ph("fwd/summaries"):
            S = self.summaries(emb, bounds, mb=getattr(self, "summary_mb", 16))
        if self.carrier is not None:
            self.carrier.reset()
        cache, hid, keys = [], [], []
        akeys = [[] for _ in range(self.probe.n)] if self.probe is not None else None
        aux, extra_loss = {}, []
        for i, (s, e) in enumerate(bounds):
            last = i == n_seg - 1
            P, rlogits = self._memory_for(i, B, emb, S, cache)
            if last and rlogits is not None and rec_target is not None and 0 <= rec_target < rlogits.shape[1]:
                rl = F.cross_entropy(rlogits, torch.tensor([rec_target], device=emb.device))
                aux["recall_loss"] = rl.detach()
                aux["recall_acc"] = (rlogits.argmax(-1) == rec_target).float().mean().detach()
                if cfg.recall_loss > 0:
                    extra_loss.append(cfg.recall_loss * rl)
            raw_prefix = None
            if last and cfg.episodic_topk > 0 and i > 0:
                with _ph("fwd/episodic"):
                    pe_ = min(p_end, e) if p_end is not None else e
                    fixed = max(cfg.num_mem, 0) + min(cfg.num_sensory, s) + max(0, pe_ - s)
                    raw_prefix, ep_aux, ep_loss = self.episodic(emb, S[:, -1], torch.cat(keys, 1) if keys else None,
                                                                s, evidence, p_end, akeys, fixed_tokens=fixed,
                                                                mem_bytes=self._nbytes(cache) // max(B, 1))
                aux.update(ep_aux)
                if ep_loss is not None and self.training and cfg.episodic_loss > 0:
                    extra_loss.append(cfg.episodic_loss * ep_loss)
            if last and not final:
                inp, pre = self._segment_inputs(emb, bounds, i, P, raw_prefix, trailing=False, p_end=p_end)
                if self.carrier is not None:
                    aux["init_cache"] = self.carrier.make_cache()
                return inp, aux
            inp, pre, gap = self._segment_inputs(emb, bounds, i, P, raw_prefix, trailing=not last, p_end=p_end,
                                                 with_gap=True)
            if self.probe is not None and not last:
                self.probe.buf = {}
                self.probe.mode = "k"
            try:
                with _ph("fwd/segment_last" if last else "fwd/segment"):
                    h, _ = self.bb.hidden(inputs_embeds=inp, **self._ckw(inp, pre, last))
            finally:
                if self.probe is not None:
                    self.probe.mode = None
            if self.probe is not None and not last:
                assert len(self.probe.buf) == self.probe.n, "probe captured no keys (fused recurrent conv path?)"
                for li in range(self.probe.n):
                    akeys[li].append(self.probe.store(self.probe.buf[li][0, pre:pre + (e - s)], li))
            hs = self._seg_hidden(h, pre, e - s, gap)
            if final:  # prefill (inference) never needs per-token outputs of earlier segments
                hid.append(hs)
            if not last:
                if cfg.num_mem > 0:
                    cache.append(h[:, -m:].clone())
                    if len(cache) > cfg.recall_cache:
                        cache.pop(0)
                if self._need_dense_keys():
                    keys.append(self.ek(hs.to(self.ek.weight.dtype)))
                if self.carrier is not None:
                    self.carrier.advance()
        return torch.cat(hid, 1), aux, extra_loss

    def forward(self, input_ids=None, labels=None, prompt_len=None, evidence=None, rec_target=None, samples=None):
        if samples is not None:
            out = self.forward_batch(samples)
        else:
            out = self._forward_single(input_ids, labels, prompt_len, evidence, rec_target)
        if self.training:  # every HMT parameter takes part in every step (lets DDP skip unused-parameter search)
            out["loss"] = out["loss"] + 0.0 * sum(p.sum() for p in self.hmt_parameters())
        return out

    def _forward_single(self, input_ids, labels, prompt_len=None, evidence=None, rec_target=None):
        cfg = self.cfg
        B, T = input_ids.shape
        bounds = segment_bounds(T, prompt_len if prompt_len is not None else T, cfg.segment_len, cfg.min_first_seg)
        emb = self.bb.embed(input_ids)
        H, aux, extra = self._run(emb, bounds, evidence, rec_target,
                                  p_end=prompt_len if prompt_len is not None else T)
        with _ph("fwd/loss"):
            loss, ntok, ncor = shifted_lm_loss(H, labels, self.bb.lm_head.weight)
        out = {"lm_loss": loss.detach(), "ntok": ntok, "ncor": ncor, "n_seg": len(bounds)}
        for x in extra:
            loss = loss + x
        out.update({k: v for k, v in aux.items() if k != "ep_chunks"})
        out["loss"] = loss
        return out

    # ------------------------------------------------------------------
    def forward_batch(self, samples):
        """Segment-synchronous batched training forward.
        samples: list of dicts {ids [T] LongTensor (device), labels [T], prompt_len, evidence, rec_target} that all have
        the same number of segments.  Only the first segment needs (left) padding; the final segment is left-padded
        to align different answer / episodic-prefix lengths.  Returns the same dict as forward (loss = mean over
        samples)."""
        cfg = self.cfg
        B = len(samples)
        if B == 1:
            s0 = samples[0]
            o = self._forward_single(s0["ids"][None], s0["labels"][None], s0["prompt_len"], s0.get("evidence"),
                                     s0.get("rec_target"))
            o["lm_losses"] = [o["lm_loss"]]
            return o
        L = cfg.segment_len
        bl = [segment_bounds(len(s["ids"]), s["prompt_len"], L, cfg.min_first_seg) for s in samples]
        n_seg = len(bl[0])
        assert n_seg >= 2 and all(len(b) == n_seg for b in bl)
        embs = [self.bb.embed(s["ids"][None])[0] for s in samples]  # list of [T_b, d]
        dev, dt = embs[0].device, embs[0].dtype
        m = max(cfg.num_mem, 1)
        k_sens = cfg.num_sensory
        # ---- representation extraction (all mid segments of all samples in one batch) ----
        j_half = max(1, int(round(L * cfg.summary_frac)))
        mids = list(range(1, n_seg - 1)) if cfg.query_full else list(range(1, n_seg))
        Tq = self.sum_prompt.to(dt)[None]
        S = torch.zeros(B, n_seg - 1, self.d, device=dev, dtype=dt) if cfg.recall else None
        if cfg.recall:
          with _ph("fwd/summaries"), (contextlib.nullcontext() if cfg.summary_grad else torch.no_grad()):
            if mids:
                xs = torch.stack([embs[b][bl[b][i][0]:bl[b][i][0] + j_half] for b in range(B) for i in mids])
                h, _ = self.bb.hidden(inputs_embeds=torch.cat([Tq.expand(xs.shape[0], 1, -1), xs, Tq.expand(xs.shape[0], 1, -1)], 1))
                S_mid = h[:, -1].view(B, len(mids), -1)
                S = S.clone()
                S[:, [i - 1 for i in mids]] = S_mid
            if cfg.query_full:
                xs = torch.stack([embs[b][bl[b][-1][0]:bl[b][-1][0] + L] for b in range(B)])
                h, _ = self.bb.hidden(inputs_embeds=torch.cat([Tq.expand(B, 1, -1), xs, Tq.expand(B, 1, -1)], 1))
                S[:, n_seg - 2] = h[:, -1]
        if self.carrier is not None:
            self.carrier.reset()
        cache, keys = [], [[] for _ in range(B)]
        akeys = [[[] for _ in range(self.probe.n)] for _ in range(B)] if self.probe is not None else None
        hid = [[] for _ in range(B)]
        aux, extra = {}, []
        for i in range(n_seg):
            last = i == n_seg - 1
            # memory prompt P [B, m, d]
            if i == 0 or cfg.num_mem <= 0 or not cache:
                P = self.mem_init.to(dt)[None].expand(B, -1, -1)
                rlogits = None
            elif cfg.recall:
                P, rlogits = self.recall(S[:, i - 1], cache)
            else:
                P, rlogits = cache[-1], None
            P_in = P if i == 0 else self.mem_in(P)
            if last and rlogits is not None:
                rt = torch.tensor([s.get("rec_target") if s.get("rec_target") is not None else -1 for s in samples], device=dev)
                ok = (rt >= 0) & (rt < rlogits.shape[1])
                if ok.any():
                    rl = F.cross_entropy(rlogits[ok], rt[ok])
                    aux["recall_loss"] = rl.detach()
                    aux["recall_acc"] = (rlogits[ok].argmax(-1) == rt[ok]).float().mean().detach()
                    if cfg.recall_loss > 0:
                        extra.append(cfg.recall_loss * rl)
            seqs, pres, lens, gaps = [], [], [], []
            ep_losses, ep_hits = [], []
            for b in range(B):
                s_, e_ = bl[b][i]
                parts = [P_in[b]] if cfg.num_mem > 0 else []
                n_raw = 0
                raw_b = None
                if last and cfg.episodic_topk > 0:
                    fixed = max(cfg.num_mem, 0) + min(k_sens, s_) + max(0, min(samples[b]["prompt_len"], e_) - s_)
                    raw, ep_aux, ep_loss = self.episodic(embs[b][None], S[b:b + 1, -1],
                                                         torch.cat(keys[b], 0)[None] if keys[b] else None, s_,
                                                         samples[b].get("evidence"), samples[b]["prompt_len"],
                                                         akeys[b] if akeys is not None else None, fixed_tokens=fixed,
                                                         mem_bytes=self._nbytes(cache) // max(B, 1))
                    raw_b = raw[0]
                    if cfg.episodic_place != "before_query":
                        parts.append(raw_b)
                        n_raw = raw.shape[1]
                    if ep_loss is not None:
                        ep_losses.append(ep_loss)
                    if "ep_hit" in ep_aux:
                        ep_hits.append(ep_aux["ep_hit"])
                kk = min(k_sens if i > 0 else 0, s_)
                if kk > 0:
                    parts.append(embs[b][s_ - kk:s_])
                if raw_b is not None and cfg.episodic_place == "before_query":
                    sp = min(max(s_, samples[b]["prompt_len"] - cfg.episodic_attn_q), e_)
                    parts += [embs[b][s_:sp], raw_b, embs[b][sp:e_]]
                    gaps_b = (sp - s_, raw_b.shape[0])
                else:
                    parts.append(embs[b][s_:e_])
                    gaps_b = None
                gaps.append(gaps_b)
                if cfg.num_mem > 0 and not last:
                    parts.append(P_in[b])
                seqs.append(torch.cat(parts, 0))
                pres.append((cfg.num_mem if cfg.num_mem > 0 else 0) + n_raw + kk)
                lens.append(e_ - s_)
            if ep_losses:
                epl = torch.stack(ep_losses).mean()
                aux["ep_loss"] = epl.detach()
                if self.training and cfg.episodic_loss > 0:
                    extra.append(cfg.episodic_loss * epl)
            if ep_hits:
                aux["ep_hit"] = torch.stack(ep_hits).mean()
            Tm = max(x.shape[0] for x in seqs)
            pads = [Tm - x.shape[0] for x in seqs]
            x = torch.stack([F.pad(q, (0, 0, p_, 0)) for q, p_ in zip(seqs, pads)])
            mask = None
            if any(pads):
                mask = torch.ones(B, Tm, dtype=torch.long, device=dev)
                for b, p_ in enumerate(pads):
                    mask[b, :p_] = 0
            ckw = {}
            if self.carrier is not None:
                if cfg.carry_clean and not last:
                    tail = cfg.num_mem if cfg.num_mem > 0 else 0
                    wm = torch.ones(B, Tm, device=dev, dtype=x.dtype)
                    for b in range(B):
                        wm[b, :pads[b] + pres[b]] = 0
                    if tail:
                        wm[:, Tm - tail:] = 0
                    ckw = self.carrier.kwargs(write_mask=wm, tail=tail)
                else:
                    ckw = self.carrier.kwargs()
            if self.probe is not None and not last:
                self.probe.mode = "k"
            try:
                h, _ = self.bb.hidden(inputs_embeds=x, attention_mask=mask, **ckw)
            finally:
                if self.probe is not None:
                    self.probe.mode = None
            for b in range(B):
                o = pads[b] + pres[b]
                hb = self._seg_hidden(h[b:b + 1], o, lens[b], gaps[b])[0]
                hid[b].append(hb)
                if self.probe is not None and not last:
                    for li in range(self.probe.n):
                        akeys[b][li].append(self.probe.store(self.probe.buf[li][b, o:o + lens[b]], li))
                if not last and self._need_dense_keys():
                    keys[b].append(self.ek(hb.to(self.ek.weight.dtype)))
            if not last:
                if cfg.num_mem > 0:
                    cache.append(h[:, -m:])
                    if len(cache) > cfg.recall_cache:
                        cache.pop(0)
                if self.carrier is not None:
                    self.carrier.advance()
        losses, ntok, ncor = [], 0, 0
        for b in range(B):
            Hb = torch.cat(hid[b], 0)
            l, n, c = chunked_ce(Hb[:-1], samples[b]["labels"][1:], self.bb.lm_head.weight)
            losses.append(l / max(n, 1))
            ntok += n
            ncor += int(c)
        loss = torch.stack(losses).mean()
        out = {"lm_loss": loss.detach(), "ntok": ntok, "ncor": ncor, "n_seg": n_seg,
               "lm_losses": [x.detach() for x in losses]}
        for e in extra:
            loss = loss + e
        out.update(aux)
        out["loss"] = loss
        return out

    @torch.no_grad()
    def prefill(self, input_ids):
        """Process all but the last segment; return the final segment's input embeddings for decoding."""
        cfg = self.cfg
        B, T = input_ids.shape
        L = T if 0 < T <= cfg.fit_len else cfg.segment_len
        bounds = segment_bounds(T, T, L, cfg.min_first_seg)
        emb = LazyEmb(self.bb, input_ids)
        return self._run(emb, bounds, final=False, p_end=T)
