"""Check forward_batch == per-sample forward (loss), and measure speed."""
import time, torch, pickle, numpy as np
from hmt2.backbone import load_backbone
from hmt2.hmt import HMT, HMTConfig
from hmt2.train import prep_sample, micro_batches
import argparse
torch.manual_seed(0)
bb = load_backbone("Qwen/Qwen3.5-0.8B-Base", dtype=torch.float32, gradient_checkpointing=True).cuda()
tr = pickle.load(open("/home/oswaldhe/hmt_work/data/train/Qwen__Qwen3.5-0.8B-Base_L16384/train.pkl", "rb"))
for cfg in [HMTConfig(segment_len=2048), HMTConfig(segment_len=2048, num_mem=8, mem_norm=True, query_full=True, episodic_topk=8, episodic_tf=0.0)]:
    m = HMT(bb, cfg).cuda().eval()
    args = argparse.Namespace(micro_bs=4, micro_tokens=65536)
    preps = [prep_sample(s, None, cfg, "cuda") for s in tr[:40]]
    preps.sort(key=lambda d: -len(d["ids"]))
    mbs = [mb for mb in micro_batches(preps, cfg, args) if len(mb) > 1][:2]
    for mb in mbs:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ob = m(samples=mb)
            singles = [m(d["ids"][None], d["labels"][None], d["prompt_len"], d["evidence"], d["rec_target"])["lm_loss"].item() for d in mb]
        print(f"n_seg={ob['n_seg']} B={len(mb)} batched per-sample {[round(x.item(),4) for x in ob['lm_losses']]} single {[round(x,4) for x in singles]}")
    # timing: train step over 16 samples, per-sample vs micro-batched
    m.train()
    batch = sorted([prep_sample(s, None, cfg, "cuda") for s in tr[100:116]], key=lambda d: -len(d["ids"]))
    for mode in ["single", "batched"]:
        torch.cuda.synchronize(); t = time.time()
        groups = [[d] for d in batch] if mode == "single" else micro_batches(batch, cfg, args)
        for g in groups:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = m(samples=g)
            (out["loss"] * len(g) / len(batch)).backward()
        torch.cuda.synchronize()
        print(f"{mode}: {time.time()-t:.1f}s for 16 samples ({len(groups)} micro-batches), peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB")
        m.zero_grad(set_to_none=True); torch.cuda.reset_peak_memory_stats()
