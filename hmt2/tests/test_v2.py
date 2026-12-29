import time, torch, pickle
from hmt2.backbone import load_backbone
from hmt2.hmt import HMT, HMTConfig
torch.manual_seed(0)
bb = load_backbone("Qwen/Qwen3.5-0.8B-Base", dtype=torch.float32, gradient_checkpointing=True).cuda()
val = pickle.load(open("/home/oswaldhe/hmt_work/data/train/Qwen__Qwen3.5-0.8B-Base_L16384/val.pkl", "rb"))
s = val["synth_16k"][0]
ids = torch.tensor(s["ids"][None].astype("int64"), device="cuda"); labels = ids.clone(); labels[:, :s["prompt_len"]] = -100
cfg = HMTConfig(segment_len=2048, num_mem=8, num_sensory=32, mem_norm=True, query_full=True, episodic_topk=8, episodic_chunk=128)
m = HMT(bb, cfg).cuda().train()
for it in range(3):
    torch.cuda.synchronize(); t = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m(ids, labels, prompt_len=s["prompt_len"], evidence=s["evidence"], rec_target=None)
    out["loss"].backward(); torch.cuda.synchronize()
    print(f"it{it} loss {out['loss'].item():.3f} lm {out['lm_loss'].item():.3f} ep_loss {out.get('ep_loss')} ep_hit {out.get('ep_hit')} {time.time()-t:.2f}s peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB")
    m.zero_grad(set_to_none=True)
m.eval()
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    inp, aux = m.prefill(ids[:, :s["prompt_len"]])
print("prefill final input", inp.shape, "chunks", aux.get("ep_chunks"), "evidence chunk", [e // 128 for e in s["evidence"]])
