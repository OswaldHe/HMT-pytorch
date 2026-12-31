"""Functional check: LoRA training step on Qwen3.5-4B for base, SWA and HMT v2.2 modes (1 GPU)."""
import sys, time, torch, pickle, argparse
from hmt2.backbone import load_backbone
from hmt2.hmt import HMT, HMTConfig, shifted_lm_loss
from hmt2.train import prep_sample
from peft import LoraConfig, get_peft_model
tr = pickle.load(open("/home/oswaldhe/hmt_work/data/train/Qwen__Qwen3.5-0.8B-Base_L16384/train.pkl", "rb"))
s = next(x for x in tr if x["type"] == "synth" and len(x["ids"]) > 14000)
for mode in ["swa", "hmt"]:
    bb = load_backbone("Qwen/Qwen3.5-4B-Base", dtype=torch.bfloat16, gradient_checkpointing=True, swa_window=8192 if mode == "swa" else 0)
    bb.lm = get_peft_model(bb.lm, LoraConfig(r=16, lora_alpha=32, target_modules="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,out_proj".split(",")), autocast_adapter_dtype=True)
    for n, p in bb.lm.named_parameters():
        if "lora_" in n: p.data = p.data.float()
    if mode == "hmt":
        cfg = HMTConfig(segment_len=2048, num_mem=8, mem_norm=True, recall_norm=True, query_full=True, episodic_topk=24, episodic_tf=0.5,
                        episodic_loss=0.0, carry_state=True, carry_clean=True, episodic_neighbors=1, episodic_merge=True, episodic_attn=8, episodic_attn_int8=True)
        m = HMT(bb, cfg).cuda().train(); m.summary_mb = 4
        d = prep_sample(s, None, cfg, "cuda")
    else:
        m = bb.cuda().train()
    torch.cuda.reset_peak_memory_stats(); t = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if mode == "hmt":
            out = m(samples=[d]); loss = out["loss"]
        else:
            ids = torch.tensor(s["ids"][None].astype("int64"), device="cuda"); lab = ids.clone(); lab[:, :s["prompt_len"]] = -100
            h, _ = bb.hidden(input_ids=ids); loss, _, _ = shifted_lm_loss(h, lab, bb.lm_head.weight)
    loss.backward(); torch.cuda.synchronize()
    ntr = sum(p.numel() for p in m.parameters() if p.requires_grad and p.grad is not None)
    print(f"{mode}: loss {loss.item():.3f} {time.time()-t:.1f}s peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB trainable-with-grad {ntr/1e6:.1f}M", flush=True)
    del m, bb; torch.cuda.empty_cache()
