"""HMT v2.2-style config on an SSM backbone: train step (carry_state + carry_clean + probe) and prefill/generate."""
import sys, time, torch, pickle, argparse
from hmt2.backbone import load_backbone
from hmt2.hmt import HMT, HMTConfig
from hmt2.train import prep_sample
from hmt2.infer import greedy_generate
name = sys.argv[1]
bb = load_backbone(name, dtype=torch.float32, gradient_checkpointing=True).cuda()
tr = pickle.load(open(f"/home/oswaldhe/hmt_work/data/train/{name.replace('/', '__')}_L16384/train.pkl", "rb"))
cfg = HMTConfig(segment_len=2048, num_mem=8, mem_norm=True, recall_norm=True, query_full=True, episodic_topk=24,
                episodic_tf=0.5, episodic_loss=0.0, carry_state=True, carry_clean=True, episodic_neighbors=1,
                episodic_merge=True, episodic_attn=24, episodic_attn_int8=True, min_first_seg=128)
m = HMT(bb, cfg).cuda().train()
s = next(x for x in tr if x["type"] == "synth" and len(x["ids"]) > 12000)
d = prep_sample(s, None, cfg, "cuda")
for it in range(2):
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m(samples=[d])
    out["loss"].backward(); torch.cuda.synchronize()
    print(f"train it{it}: loss {out['loss'].item():.3f} ep_hit {out.get('ep_hit')} {time.time()-t:.1f}s peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB")
    m.zero_grad(set_to_none=True)
m.eval(); bb.to(torch.bfloat16)
with torch.no_grad():
    inp, aux = m.prefill(d["ids"][None, :d["prompt_len"]])
    o = greedy_generate(bb, 16, inputs_embeds=inp, eos_ids={bb.tokenizer.eos_token_id}, init_cache=aux.get("init_cache"))
print("gen:", repr(bb.tokenizer.decode(o)), "| gold:", repr(bb.tokenizer.decode(d["ids"][d["prompt_len"]:].tolist())))
