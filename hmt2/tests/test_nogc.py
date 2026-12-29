import time, torch, pickle, argparse
from hmt2.backbone import load_backbone
from hmt2.hmt import HMT, HMTConfig
from hmt2.train import prep_sample
tr = pickle.load(open("/home/oswaldhe/hmt_work/data/train/Qwen__Qwen3.5-0.8B-Base_L16384/train.pkl", "rb"))
batch = sorted([s for s in tr[100:140]], key=lambda s: -len(s["ids"]))[:16]
for gc in [True, False]:
    bb = load_backbone("Qwen/Qwen3.5-0.8B-Base", dtype=torch.float32, gradient_checkpointing=gc).cuda()
    m = HMT(bb, HMTConfig(segment_len=2048)).cuda().train()
    opt_state = sum(p.numel() for p in m.parameters()) * 8 / 1e9
    preps = [prep_sample(s, None, m.cfg, "cuda") for s in batch]
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
    try:
        for d in preps:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = m(samples=[d])
            (out["loss"] / 16).backward()
        torch.cuda.synchronize()
        print(f"gc={gc}: {time.time()-t:.1f}s for 16 samples (max len {len(preps[0]['ids'])}), peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB (+{opt_state:.1f}GB Adam)")
    except torch.OutOfMemoryError:
        print(f"gc={gc}: OOM")
    del m, bb; torch.cuda.empty_cache()
