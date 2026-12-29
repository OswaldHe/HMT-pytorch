"""Sanity checks for hmt2.HMT (run on a GPU node)."""
import time, torch
from hmt2.backbone import load_backbone
from hmt2.hmt import HMT, HMTConfig, shifted_lm_loss

torch.manual_seed(0)
bb = load_backbone("Qwen/Qwen3.5-0.8B-Base", dtype=torch.float32, gradient_checkpointing=True).cuda()
T = 16384
ids = torch.randint(100, 50000, (1, T), device="cuda")
labels = ids.clone()

# 1) degenerate HMT (no memory/sensory/recall, one segment) == baseline
cfg0 = HMTConfig(segment_len=T, num_mem=0, num_sensory=0, recall=False)
h0 = HMT(bb, cfg0).cuda().eval()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    hb, _ = bb.hidden(input_ids=ids)
    lb, _, _ = shifted_lm_loss(hb, labels, bb.lm_head.weight)
    lh = h0(ids, labels)["loss"]
print(f"baseline loss {lb.item():.5f}  degenerate HMT loss {lh.item():.5f}")
assert abs(lb.item() - lh.item()) < 1e-3

# 2) full HMT forward/backward timing + memory
for cfg in [HMTConfig(segment_len=2048, num_mem=1, num_sensory=32, recall=True),
            HMTConfig(segment_len=2048, num_mem=16, num_sensory=64, recall=True, mem_norm=True, query_full=True)]:
    m = HMT(bb, cfg).cuda().train()
    for it in range(3):
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = m(ids, labels, recall_target=torch.tensor([3], device="cuda"))
        out["loss"].backward()
        torch.cuda.synchronize()
        g = sum(p.grad.norm().item() for p in m.hmt_parameters() if p.grad is not None)
        print(f"{cfg.num_mem=} it{it}: loss {out['loss'].item():.4f} n_seg {out['n_seg']} recall_loss {out.get('recall_loss')} "
              f"time {time.time()-t:.2f}s peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB hmt-grad-norm {g:.3e}")
        m.zero_grad(set_to_none=True); bb.zero_grad(set_to_none=True)

# 3) baseline fwd/bwd timing at 16K
bb.train()
for it in range(2):
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hb, _ = bb.hidden(input_ids=ids)
        lb, _, _ = shifted_lm_loss(hb, labels, bb.lm_head.weight)
    lb.backward(); torch.cuda.synchronize()
    print(f"baseline it{it}: time {time.time()-t:.2f}s peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB")
    bb.zero_grad(set_to_none=True)

# 4) HMT generation path
m.eval()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    inp, aux = m.prefill(ids[:, :10000])
print("prefill final-segment input", inp.shape)
