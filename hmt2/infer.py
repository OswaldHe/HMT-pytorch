"""Inference wrappers shared by the RULER / LongBench evaluators.

A model spec is a dict:
  {"backbone": hf_name, "ckpt": optional dir saved by hmt2/train.py, "mode": "base" | "trunc" | "hmt",
   "max_len": int (trunc / base context cap), "hmt": optional HMTConfig overrides}
"""
from __future__ import annotations

import json
import os

import torch

from hmt2.backbone import load_backbone
from hmt2.hmt import HMT, HMTConfig


@torch.no_grad()
def greedy_generate(bb, max_new_tokens, input_ids=None, inputs_embeds=None, eos_ids=(), stop_ids=()):
    h, pkv = bb.hidden(input_ids=input_ids, inputs_embeds=inputs_embeds, use_cache=True)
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
        if ckpt:
            meta = json.load(open(os.path.join(ckpt, "meta.json")))
            backbone = meta["backbone"]
            if meta.get("hmt") is not None:
                hmt_cfg = HMTConfig(**meta["hmt"])
        else:
            backbone = spec["backbone"]
        if self.mode == "hmt" and hmt_cfg is None:
            hmt_cfg = HMTConfig()
        if hmt_cfg is not None and spec.get("hmt"):
            for k, v in spec["hmt"].items():
                setattr(hmt_cfg, k, v)
        self.bb = load_backbone(backbone, dtype=torch.bfloat16)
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
        return self.tok(text, add_special_tokens=True)["input_ids"]

    @torch.no_grad()
    def generate_ids(self, ids, max_new_tokens, stop_ids=()):
        if self.mode in ("base", "trunc"):
            ids = middle_truncate(ids, self.spec.get("max_len"))
            x = torch.tensor([ids], device=self.device)
            return greedy_generate(self.bb, max_new_tokens, input_ids=x, eos_ids=self.eos_ids, stop_ids=stop_ids)
        x = torch.tensor([ids], device=self.device)
        inp, _ = self.model.prefill(x)
        return greedy_generate(self.bb, max_new_tokens, inputs_embeds=inp, eos_ids=self.eos_ids, stop_ids=stop_ids)

    def generate(self, text, max_new_tokens, stop_ids=()):
        ids = self.encode(text)
        out = self.generate_ids(ids, max_new_tokens, stop_ids)
        return self.tok.decode(out, skip_special_tokens=True), len(ids)
