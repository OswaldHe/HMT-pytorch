import time, torch
from hmt2.backbone import load_backbone
from hmt2.hmt import shifted_lm_loss
ids = torch.randint(100, 20000, (1, 6000), device="cuda")
full = load_backbone("Qwen/Qwen3.5-0.8B-Base").cuda().eval()
swa_big = load_backbone("Qwen/Qwen3.5-0.8B-Base", swa_window=8192).cuda().eval()
with torch.no_grad():
    a, _ = full.hidden(input_ids=ids); b, _ = swa_big.hidden(input_ids=ids)
print("SWA(W>=T) vs full rel err", ((a - b).float().abs().mean() / a.float().abs().mean()).item())
del swa_big
swa = load_backbone("Qwen/Qwen3.5-0.8B-Base", swa_window=2048).cuda().eval()
with torch.no_grad():
    c, _ = swa.hidden(input_ids=ids)
    # decode consistency: prefill T-1 then one token == full prefill last position
    h1, pkv = swa.hidden(input_ids=ids[:, :-1], use_cache=True)
    h2, _ = swa.hidden(input_ids=ids[:, -1:], past_key_values=pkv, use_cache=True)
print("SWA(2K) vs full rel err (should be >0)", ((a - c).float().abs().mean() / a.float().abs().mean()).item())
print("SWA decode-step vs prefill rel err", ((h2[:, -1] - c[:, -1]).float().abs().mean() / c[:, -1].float().abs().mean()).item())
del swa, full
tr = load_backbone("Qwen/Qwen3.5-0.8B-Base", dtype=torch.float32, gradient_checkpointing=True, swa_window=2048).cuda().train()
x = torch.randint(100, 20000, (1, 16384), device="cuda")
for it in range(2):
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h, _ = tr.hidden(input_ids=x); l, _, _ = shifted_lm_loss(h, x, tr.lm_head.weight)
    l.backward(); torch.cuda.synchronize()
    print(f"SWA-2K train 16K fwd+bwd {time.time()-t:.2f}s peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB")
    tr.zero_grad(set_to_none=True)
