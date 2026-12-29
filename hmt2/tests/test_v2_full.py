import time, torch, pickle, argparse
from hmt2.backbone import load_backbone
from hmt2.hmt import HMT, HMTConfig
from hmt2.train import prep_sample, micro_batches
from hmt2.infer import greedy_generate
bb = load_backbone("Qwen/Qwen3.5-0.8B-Base", dtype=torch.float32, gradient_checkpointing=True).cuda()
tr = pickle.load(open("/home/oswaldhe/hmt_work/data/train/Qwen__Qwen3.5-0.8B-Base_L16384/train.pkl", "rb"))
for carry in [False, True]:
    cfg = HMTConfig(segment_len=2048, num_mem=8, mem_norm=True, recall_norm=True, query_full=True, episodic_topk=16,
                    episodic_heads=4, carry_state=carry, min_first_seg=128)
    m = HMT(bb, cfg).cuda().train()
    args = argparse.Namespace(micro_bs=2, micro_tokens=65536)
    preps = sorted([prep_sample(s, None, cfg, "cuda") for s in tr[:30] if s["type"] == "synth"], key=lambda d: -len(d["ids"]))
    mb = [g for g in micro_batches(preps, cfg, args) if len(g) == 2][0]
    torch.cuda.synchronize(); t = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = m(samples=mb)
    out["loss"].backward(); torch.cuda.synchronize()
    bad = [n for n, p in m.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    print(f"carry={carry}: loss {out['loss'].item():.3f} lm {out['lm_loss'].item():.3f} ep_loss {out.get('ep_loss')} ep_hit {out.get('ep_hit')} "
          f"recall_loss {out.get('recall_loss')} {time.time()-t:.1f}s nonfinite-grads {bad[:3]}")
    m.zero_grad(set_to_none=True); m.eval()
    s = preps[0]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        inp, aux = m.prefill(s["ids"][None, :s["prompt_len"]])
        o = greedy_generate(bb, 16, inputs_embeds=inp, eos_ids={bb.tokenizer.eos_token_id}, init_cache=aux.get("init_cache"))
    print("   gen:", repr(bb.tokenizer.decode(o)), "| gold:", repr(bb.tokenizer.decode(s["ids"][s["prompt_len"]:].tolist())))
