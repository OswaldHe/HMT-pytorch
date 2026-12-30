"""Uniform wrapper around the causal-LM backbones used with HMT v2.

Supported families
  * Qwen3.5 (transformers, hybrid Gated-DeltaNet + gated attention)   e.g. Qwen/Qwen3.5-0.8B-Base
  * flash-linear-attention models (GDN / GKA / ...)                     e.g. m-a-p/1.3B-100B-GatedDeltaNet-pure
  * openeurollm ComplexKDA checkpoints (trust_remote_code)              e.g. openeurollm/kda-sigmoid-1.3B-100B

The wrapper exposes
  embed(input_ids)                 -> token embeddings
  hidden(inputs_embeds|input_ids)  -> final (normed) hidden states, optional recurrent cache
  logits(h)                        -> lm_head(h)
"""
from __future__ import annotations

import os
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig


def _patch_complex_kda(model):
    """The ComplexKDA remote code only uses Triton kernels from its own fla fork (needs a `sign` arg).
    For unsigned-gate checkpoints sign is None, which is exactly upstream fla's chunk_kda, so we route
    the kernel calls there.  Parity with the torch path is checked in hmt2/tests/test_backbones.py."""
    import sys
    mod = sys.modules[type(model).__module__]
    from fla.ops.kda import chunk_kda, fused_recurrent_kda

    def _wrap(fn):
        def f(*args, sign=None, **kw):
            assert sign is None, "signed-gate ComplexKDA checkpoints need the ComplexKDA fla fork"
            return fn(*args, **kw)
        return f

    mod._CHUNK_KDA = _wrap(chunk_kda)
    mod._FUSED_RECURRENT_KDA = _wrap(fused_recurrent_kda)
    mod.HAS_KERNEL = True
    mod.USE_KERNEL = torch.cuda.is_available() and os.environ.get("COMPLEX_KDA_BACKEND", "auto") != "torch"
    return model


def doc_prefix(name, tokenizer):
    """Token ids that start a document, as each family was pretrained (tokenizer defaults differ in transformers 5)."""
    from transformers import PretrainedConfig
    mt = PretrainedConfig.get_config_dict(name)[0].get("model_type", "")
    if mt == "complex_kda":
        return [tokenizer.eos_token_id]          # model card: documents were separated by EOS, BOS never seen
    if mt.startswith("qwen3_5"):
        return []                                # Qwen has no BOS
    probe = tokenizer("hello", add_special_tokens=True)["input_ids"]
    bare = tokenizer("hello", add_special_tokens=False)["input_ids"]
    return probe[: len(probe) - len(bare)] if probe[-len(bare):] == bare else []


class Backbone(nn.Module):
    def __init__(self, name: str, dtype=torch.bfloat16, attn_impl: str = "sdpa", gradient_checkpointing=False,
                 trust_remote_code=False, swa_window: int = 0):
        super().__init__()
        self.name = name
        from transformers import PretrainedConfig
        self.model_type = PretrainedConfig.get_config_dict(name)[0].get("model_type", "")
        kwargs = dict(dtype=dtype)
        self.swa_window = swa_window
        if self.model_type.startswith("qwen3_5"):
            if swa_window:
                from hmt2.swa import register
                register()
                attn_impl = "hmt_swa"
            kwargs["attn_implementation"] = attn_impl
            self.family = "qwen3_5"
        elif self.model_type == "complex_kda":
            self.family = "complex_kda"
            trust_remote_code = True
        else:
            import fla  # noqa: F401  (registers fla model classes with transformers Auto*)
            self.family = "fla"
        self.lm = AutoModelForCausalLM.from_pretrained(name, trust_remote_code=trust_remote_code, **kwargs)
        if self.family == "complex_kda":
            _patch_complex_kda(self.lm)
        if swa_window:
            assert self.family == "qwen3_5", "SWA baseline is for attention / hybrid models"
            self.lm.config.hmt_swa_window = swa_window
            tc = getattr(self.lm.config, "text_config", None)
            if tc is not None:
                tc.hmt_swa_window = swa_window
        self.tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=trust_remote_code)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.prefix_ids = doc_prefix(name, self.tokenizer)
        # plain (non-registered) references into self.lm, so state_dict() has no duplicated tensors
        object.__setattr__(self, "decoder", self.lm.get_decoder() if hasattr(self.lm, "get_decoder") else self.lm.model)
        object.__setattr__(self, "lm_head", self.lm.get_output_embeddings())
        object.__setattr__(self, "embed_tokens", self.lm.get_input_embeddings())
        self.hidden_size = self.embed_tokens.weight.shape[1]
        if gradient_checkpointing:
            self.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.lm.config.use_cache = False

    # ------------------------------------------------------------------
    @property
    def config(self):
        return self.lm.config

    def embed(self, input_ids):
        return self.embed_tokens(input_ids)

    def hidden(self, inputs_embeds=None, input_ids=None, past_key_values=None, use_cache=False,
               attention_mask=None, position_ids=None, **extra):
        kw = dict(inputs_embeds=inputs_embeds, input_ids=input_ids, use_cache=use_cache, **extra)
        if past_key_values is not None:
            kw["past_key_values"] = past_key_values
        if attention_mask is not None:
            kw["attention_mask"] = attention_mask
        if position_ids is not None:
            kw["position_ids"] = position_ids
        out = self.decoder(**kw)
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        pkv = getattr(out, "past_key_values", None) if use_cache else None
        return h, pkv

    def logits(self, h):
        return self.lm_head(h)


def load_backbone(name, **kw) -> Backbone:
    return Backbone(name, **kw)
