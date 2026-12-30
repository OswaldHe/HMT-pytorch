"""Prime a Gated KalmaNet (GKA, arXiv:2511.21016) LM from the pretrained GDN-1.3B checkpoint.

No small pretrained GKA checkpoint exists, but fla's GKA layer shares the GDN parameterisation (q/k/v + short convs,
a_proj/A_log/dt_bias forgetting gate, b_proj input gate, g_proj/o_norm output gate, o_proj); GKA only adds a bias on
b_proj and an `alpha_proj` (mix of ridge solution and raw query).  We copy everything else and then continue
pretraining briefly (hmt2/train.py --mode base on the FineWeb-Edu pack built by `--build_data`).

  python -m hmt2.prime_gka --convert                 # -> $HMT_WORK/models/gka-1.3B-from-gdn-init
  python -m hmt2.prime_gka --build_data --n_tokens 300000000 --seq_len 4096
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import shutil

import numpy as np

WORK = os.environ.get("HMT_WORK", "/home/oswaldhe/hmt_work")
SRC = "m-a-p/1.3B-100B-GatedDeltaNet-pure"


def convert(args):
    import torch
    import fla  # noqa: F401
    from fla.models import GKAConfig, GKAForCausalLM
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    src_dir = snapshot_download(SRC)
    gcfg = json.load(open(os.path.join(src_dir, "config.json")))
    split = max(1, gcfg["head_dim"] // 128)  # fla GKA kernels support head_dim <= 128: split each GDN head
    cfg = GKAConfig(hidden_size=gcfg["hidden_size"], head_dim=gcfg["head_dim"] // split, num_heads=gcfg["num_heads"] * split,
                    expand_v=gcfg.get("expand_v", 1), num_hidden_layers=gcfg["num_hidden_layers"],
                    hidden_ratio=gcfg.get("hidden_ratio", 4), intermediate_size=gcfg.get("intermediate_size"),
                    vocab_size=gcfg["vocab_size"], conv_size=gcfg.get("conv_size", 4), norm_eps=gcfg["norm_eps"],
                    tie_word_embeddings=gcfg.get("tie_word_embeddings", False), max_position_embeddings=4096,
                    bos_token_id=gcfg.get("bos_token_id", 1), eos_token_id=gcfg.get("eos_token_id", 2),
                    num_iter=args.num_iter, fuse_cross_entropy=False)
    model = GKAForCausalLM(cfg)
    sd = {}
    for f in sorted(glob.glob(os.path.join(src_dir, "*.safetensors"))):
        sd.update(load_file(f))
    sd = {k: v for k, v in sd.items() if not k.endswith("attn.D")}
    if split > 1:
        for k in list(sd):
            if k.endswith(("attn.a_proj.weight", "attn.b_proj.weight", "attn.A_log", "attn.dt_bias")):
                sd[k] = sd[k].repeat_interleave(split, dim=0)   # per-head gates -> each sub-head
            elif k.endswith("attn.o_norm.weight"):
                sd[k] = sd[k].view(split, -1).mean(0)           # per-head-dim norm weight of the smaller heads
    print(f"head split x{split}: {gcfg['num_heads']}x{gcfg['head_dim']} -> {cfg.num_heads}x{cfg.head_dim}")
    tgt = model.state_dict()
    with torch.no_grad():
        for n, p in tgt.items():
            if "alpha_proj" in n or n.endswith("b_proj.bias"):
                p.zero_()
    missing, unexpected = model.load_state_dict(sd, strict=False)
    print("missing (new GKA params):", sorted(set(m.split(".", 3)[-1] for m in missing)))
    print("unexpected:", unexpected)
    out = os.path.join(WORK, "models/gka-1.3B-from-gdn-init")
    os.makedirs(out, exist_ok=True)
    model.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    for f in os.listdir(src_dir):
        if f.startswith(("tokenizer", "special_tokens")):
            shutil.copy(os.path.join(src_dir, f), out)
    print("saved", out)


def build_data(args):
    """FineWeb-Edu packed into seq_len windows (EOS-separated docs, BOS at window start), GDN tokenizer."""
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(SRC)
    d = snapshot_download("HuggingFaceFW/fineweb-edu", repo_type="dataset",
                          allow_patterns=[f"sample/10BT/00{i}_00000.parquet" for i in range(args.n_files)])
    files = sorted(glob.glob(os.path.join(d, "sample/10BT/*.parquet")))
    bos, eos = tok.bos_token_id, tok.eos_token_id
    windows, buf, total = [], [bos], 0
    L = args.seq_len
    for f in files:
        texts = pq.read_table(f, columns=["text"]).column("text").to_pylist()
        for i in range(0, len(texts), 256):
            enc = tok(texts[i:i + 256], add_special_tokens=False)["input_ids"]
            for ids in enc:
                buf += ids + [eos]
                while len(buf) >= L:
                    windows.append({"ids": np.array(buf[:L], dtype=np.int32), "prompt_len": L, "type": "pg19",
                                    "evidence": None})
                    buf = [bos] + buf[L:]
                    total += L
            if total >= args.n_tokens:
                break
        print(f"{f}: {total / 1e6:.0f}M tokens", flush=True)
        if total >= args.n_tokens:
            break
    out = os.path.join(WORK, f"data/train/fineweb_gdn_tok_L{L}")
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(0)
    rng.shuffle(windows)
    val = {"pg19_4k": windows[:64]}
    pickle.dump(windows[64:], open(os.path.join(out, "train.pkl"), "wb"))
    pickle.dump(val, open(os.path.join(out, "val.pkl"), "wb"))
    print("windows", len(windows), "->", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--convert", action="store_true")
    p.add_argument("--build_data", action="store_true")
    p.add_argument("--num_iter", type=int, default=30)
    p.add_argument("--n_tokens", type=int, default=300_000_000)
    p.add_argument("--seq_len", type=int, default=4096)
    p.add_argument("--n_files", type=int, default=2)
    a = p.parse_args()
    if a.convert:
        convert(a)
    if a.build_data:
        build_data(a)
