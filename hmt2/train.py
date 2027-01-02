"""Fine-tune a backbone with or without HMT on the fixed mixture built by hmt2/data.py.

torchrun --nproc_per_node 4 -m hmt2.train --backbone Qwen/Qwen3.5-0.8B-Base --mode hmt --run NAME [--hmt.* ...]

Both modes consume the identical sample stream (same order, same tokens); only the model differs.
Logs: $HMT_WORK/logs/<run>/{metrics.jsonl, train.log, tb/};  checkpoint: $HMT_WORK/ckpt/<run>/{model.pt, meta.json}
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import random
import time
from dataclasses import fields

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from hmt2.backbone import load_backbone
from hmt2.hmt import HMT, HMTConfig, shifted_lm_loss, segment_bounds

WORK = os.environ.get("HMT_WORK", "/home/oswaldhe/hmt_work")


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", required=True)
    p.add_argument("--mode", choices=["base", "hmt"], required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--data", default=None, help="dir with train.pkl/val.pkl (default from backbone + max_len)")
    p.add_argument("--max_len", type=int, default=16384)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--global_bs", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--hmt_lr", type=float, default=2e-4)
    p.add_argument("--min_lr_ratio", type=float, default=0.1)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--wd", type=float, default=0.0)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--eval_every", type=int, default=150)
    p.add_argument("--log_every", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no_gc", action="store_true", help="disable gradient checkpointing")
    p.add_argument("--freeze_backbone", action="store_true")
    p.add_argument("--init_ckpt", default=None, help="initialise (backbone and/or HMT params) from a checkpoint")
    p.add_argument("--stage1_steps", type=int, default=0, help="HMT paper stage 1: first N steps with <=2 segments, no recall")
    p.add_argument("--save_every", type=int, default=0)
    p.add_argument("--val_limit", type=int, default=0, help="cap samples per validation set (0 = all)")
    p.add_argument("--lora_r", type=int, default=0, help="LoRA rank for the backbone (0 = full fine-tuning)")
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_targets", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj,in_proj_qkv,in_proj_z,out_proj")
    p.add_argument("--zero1", action="store_true", help="shard AdamW states across ranks (ZeRO-1; identical math)")
    p.add_argument("--summary_mb", type=int, default=16, help="segments per summary forward (memory only)")
    p.add_argument("--swa_window", type=int, default=0, help="base mode: sliding-window attention baseline (window)")
    p.add_argument("--micro_bs", type=int, default=1, help="HMT: max samples per segment-synchronous micro-batch")
    p.add_argument("--micro_tokens", type=int, default=49152, help="HMT: max tokens per micro-batch")
    p.add_argument("--profile_step", type=int, default=0,
                   help="timing only: phase timers (synchronising) at this step, a kernel profile at the next one")
    for f in fields(HMTConfig):
        p.add_argument(f"--hmt.{f.name}", dest=f"hmt__{f.name}", type=type(f.default) if not isinstance(f.default, bool) else (lambda s: s.lower() in ("1", "true", "yes")), default=f.default)
    return p.parse_args()


def setup():
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    return rank, world, local


def lr_at(step, args):
    if step < args.warmup:
        return (step + 1) / args.warmup
    prog = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


def make_labels(s, device):
    ids = torch.from_numpy(s["ids"].astype(np.int64)).to(device)[None]
    labels = ids.clone()
    if s["type"] != "pg19":
        labels[:, : s["prompt_len"]] = -100
    return ids, labels


def recall_target(s, cfg: HMTConfig):
    if s.get("evidence") is None:
        return None
    T = len(s["ids"])
    b = segment_bounds(T, s["prompt_len"], cfg.segment_len, cfg.min_first_seg)
    pos = s["evidence"][0]
    for i, (a, e) in enumerate(b):
        if a <= pos < e:
            return i if i < len(b) - 1 else -1
    return -1


class BaseLM(torch.nn.Module):
    """Plain full-context fine-tuning of the backbone (the no-HMT baseline)."""

    def __init__(self, bb):
        super().__init__()
        self.bb = bb

    def forward(self, ids, labels, **kw):
        h, _ = self.bb.hidden(input_ids=ids)
        loss, ntok, ncor = shifted_lm_loss(h, labels, self.bb.lm_head.weight)
        return {"loss": loss, "lm_loss": loss.detach(), "ntok": ntok, "ncor": ncor, "n_seg": 1}


def prep_sample(s, args, cfg, device, stage1=False):
    ids, labels = make_labels(s, device)
    ids, labels = ids[0], labels[0]
    P = s["prompt_len"] if s["type"] != "pg19" else ids.shape[0]
    ev = list(s["evidence"]) if s.get("evidence") else None
    rt = recall_target(s, cfg)
    if stage1:
        keep = 2 * cfg.segment_len
        if ids.shape[0] > keep:
            cut = ids.shape[0] - keep
            ids, labels = ids[cut:], labels[cut:]
            P = max(1, P - cut)
            ev = [e - cut for e in ev if e >= cut] if ev else None
        rt = None
    return {"ids": ids, "labels": labels, "prompt_len": P, "evidence": ev or None, "rec_target": rt,
            "type": s["type"]}


def n_segments(d, cfg):
    return len(segment_bounds(len(d["ids"]), d["prompt_len"], cfg.segment_len, cfg.min_first_seg))


def micro_batches(samples, cfg, args):
    """Group consecutive samples with equal segment counts (>=2) into micro-batches."""
    out, cur = [], []
    for d in samples:
        ns = n_segments(d, cfg)
        if cur and (ns != cur[0][1] or ns < 2 or len(cur) >= args.micro_bs
                    or sum(len(x["ids"]) for x, _ in cur) + len(d["ids"]) > args.micro_tokens):
            out.append([x for x, _ in cur])
            cur = []
        cur.append((d, ns))
    if cur:
        out.append([x for x, _ in cur])
    return out


def forward_sample(model, s, args, cfg, device, stage1=False):
    ids, labels = make_labels(s, device)
    if args.mode == "base":
        return model(ids, labels)
    P = s["prompt_len"] if s["type"] != "pg19" else ids.shape[1]
    ev = list(s["evidence"]) if s.get("evidence") else None
    if stage1:
        # paper stage 1: 2 segments, no recall -> keep the last 2*L tokens
        keep = 2 * cfg.segment_len
        if ids.shape[1] > keep:
            cut = ids.shape[1] - keep
            ids, labels = ids[:, cut:], labels[:, cut:]
            P = max(1, P - cut)
            ev = [e - cut for e in ev if e >= cut] if ev else None
        return model(ids, labels, prompt_len=P, evidence=ev or None)
    rt = recall_target(s, cfg)
    return model(ids, labels, prompt_len=P, evidence=ev, rec_target=rt)


@torch.no_grad()
def evaluate(model, val, args, cfg, device, rank, world):
    model.eval()
    res = {}
    for name, samples in val.items():
        mine = samples[rank::world]
        tot = torch.zeros(7, device=device, dtype=torch.float64)  # loss_sum, ntok, ncor, exact, n, ep_hit, n_ep
        for s in mine:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = forward_sample(model, s, args, cfg, device)
            n_ans = out["ntok"]
            tot[0] += float(out["lm_loss"]) * n_ans
            tot[1] += n_ans
            tot[2] += out["ncor"]
            tot[3] += float(out["ncor"] == n_ans)
            tot[4] += 1
            if "ep_hit" in out:
                tot[5] += float(out["ep_hit"])
                tot[6] += 1
        dist.all_reduce(tot)
        res[name] = {"loss": (tot[0] / tot[1].clamp(min=1)).item(), "tok_acc": (tot[2] / tot[1].clamp(min=1)).item(),
                     "exact": (tot[3] / tot[4].clamp(min=1)).item()}
        if tot[6] > 0:
            res[name]["ep_hit"] = (tot[5] / tot[6]).item()
    model.train()
    return res


def main():
    args = parse()
    rank, world, local = setup()
    device = torch.device("cuda", local)
    torch.manual_seed(args.seed)
    random.seed(args.seed * 1000 + rank)  # python RNG (episodic teacher forcing) -- reproducible runs
    import subprocess
    args.git_launch = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "HEAD"],
                                     capture_output=True, text=True).stdout.strip()  # provenance at launch, not at save
    cfg = HMTConfig(**{f.name: getattr(args, f"hmt__{f.name}") for f in fields(HMTConfig)})
    if args.mode == "hmt" and cfg.episodic_topk > 0 and cfg.min_first_seg < cfg.episodic_chunk:
        cfg.min_first_seg = cfg.episodic_chunk
    log_dir = os.path.join(WORK, "logs", args.run)
    ckpt_dir = os.path.join(WORK, "ckpt", args.run)
    if rank == 0:
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(ckpt_dir, exist_ok=True)
        json.dump({**vars(args), "hmt_cfg": cfg.to_dict() if args.mode == "hmt" else None}, open(os.path.join(log_dir, "args.json"), "w"), indent=1)
    data_dir = args.data or os.path.join(WORK, "data/train", args.backbone.replace("/", "__") + f"_L{args.max_len}")
    train = pickle.load(open(os.path.join(data_dir, "train.pkl"), "rb"))
    val = pickle.load(open(os.path.join(data_dir, "val.pkl"), "rb"))
    if args.val_limit:
        val = {k: v[:args.val_limit] for k, v in val.items()}

    bb = load_backbone(args.backbone, dtype=torch.bfloat16 if args.lora_r else torch.float32,
                       gradient_checkpointing=not args.no_gc, swa_window=args.swa_window)
    if args.lora_r:
        # frozen bf16 backbone + fp32 LoRA adapters on its linear layers (HMT parameters stay fully trainable)
        from peft import LoraConfig, get_peft_model
        lcfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.0,
                          target_modules=args.lora_targets.split(","), bias="none")
        bb.lm = get_peft_model(bb.lm, lcfg, autocast_adapter_dtype=True)
        for n, p_ in bb.lm.named_parameters():
            if "lora_" in n:
                p_.data = p_.data.float()
        if rank == 0:
            bb.lm.print_trainable_parameters()
    model = HMT(bb, cfg) if args.mode == "hmt" else BaseLM(bb)
    if args.init_ckpt:
        sd = torch.load(os.path.join(args.init_ckpt, "model.pt"), map_location="cpu", weights_only=True)
        if args.mode == "base":
            sd = {k: v for k, v in sd.items() if k.startswith("bb.")}
        elif not any(k.startswith("bb.") for k in sd):
            sd = {"bb." + k: v for k, v in sd.items()}
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if rank == 0:
            print(f"init from {args.init_ckpt}: missing {len(missing)} unexpected {len(unexpected)}", flush=True)
    model.to(device)
    if args.freeze_backbone:
        for p in bb.parameters():
            p.requires_grad_(False)
    hmt_params = model.hmt_parameters() if args.mode == "hmt" else []
    hmt_ids = {id(p) for p in hmt_params}
    bb_params = [p for p in model.parameters() if id(p) not in hmt_ids and p.requires_grad]
    groups = [{"params": bb_params, "lr": args.lr, "base_lr": args.lr}]
    if hmt_params:
        groups.append({"params": hmt_params, "lr": args.hmt_lr, "base_lr": args.hmt_lr})
    if args.zero1:
        from torch.distributed.optim import ZeroRedundancyOptimizer
        opt = ZeroRedundancyOptimizer(groups[0]["params"], optimizer_class=torch.optim.AdamW, lr=groups[0]["lr"],
                                      betas=(0.9, 0.95), weight_decay=args.wd)
        for g in groups[1:]:
            opt.add_param_group(g)
        for g, src in zip(opt.param_groups, groups):
            g["base_lr"] = src["base_lr"]
    else:
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=args.wd, fused=True)
    if args.mode == "hmt":
        model.summary_mb = args.summary_mb
    # gradient_as_bucket_view: grads live in DDP's buckets (no second copy) -- memory only, identical math
    dmodel = DDP(model, device_ids=[local], find_unused_parameters=False, gradient_as_bucket_view=True)

    n_params = sum(p.numel() for p in model.parameters())
    n_hmt = sum(p.numel() for p in hmt_params)
    accum = args.global_bs // world
    assert accum * world == args.global_bs
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(train))
    need = args.steps * args.global_bs
    if need > len(order):
        order = np.concatenate([order] + [rng.permutation(len(train)) for _ in range(need // len(train))])
    if rank == 0:
        print(f"params {n_params / 1e6:.1f}M (hmt {n_hmt / 1e6:.2f}M), train samples {len(train)}, steps {args.steps}, "
              f"global bs {args.global_bs}, epochs {need / len(train):.2f}", flush=True)
        from torch.utils.tensorboard import SummaryWriter
        tb = SummaryWriter(os.path.join(log_dir, "tb"))
        mfile = open(os.path.join(log_dir, "metrics.jsonl"), "a")

    def log(rec):
        if rank == 0:
            mfile.write(json.dumps(rec) + "\n")
            mfile.flush()
            for k, v in rec.items():
                if isinstance(v, (int, float)) and k != "step":
                    tb.add_scalar(k, v, rec["step"])

    types = ["longalign", "synth", "pg19"]
    acc = torch.zeros(len(types), 2, device=device, dtype=torch.float64)
    AUX = ["recall_acc", "recall_loss", "ep_loss", "ep_hit", "dense_hit"]
    aux_acc = torch.zeros(len(AUX), 2, device=device, dtype=torch.float64)
    tok_count = 0
    n_mb_total = 0
    t_last = time.time()
    dmodel.train()
    for step in range(args.steps):
        stage1 = step < args.stage1_steps
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * lr_at(step, args)
        batch = [train[i] for i in order[step * args.global_bs:(step + 1) * args.global_bs]]
        batch.sort(key=lambda s: -len(s["ids"]))  # balance work across ranks
        mine = batch[rank::world]
        if args.mode == "hmt":
            preps = [prep_sample(s, args, cfg, device, stage1) for s in mine]
            mbs = micro_batches(preps, cfg, args)
        else:
            mbs = [[s] for s in mine]
        timing = args.profile_step and step + 1 == args.profile_step
        kprof = None
        if timing:
            import hmt2.hmt as hmt_mod
            hmt_mod.PROF = {}
            ph_t = {"fwd_total": 0.0, "bwd_total": 0.0}
        if args.profile_step and step + 1 == args.profile_step + 1 and rank == 0:
            from torch.profiler import profile, ProfilerActivity
            kprof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
            kprof.__enter__()
        for j, mb in enumerate(mbs):
            sync = j == len(mbs) - 1
            ctx = dmodel.no_sync() if not sync else _null()
            with ctx:
                if timing:
                    torch.cuda.synchronize()
                    t_f = time.time()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    if args.mode == "hmt":
                        out = dmodel(samples=mb)
                    else:
                        out = forward_sample(dmodel, mb[0], args, cfg, device, stage1)
                        out["lm_losses"] = [out["lm_loss"]]
                if timing:
                    torch.cuda.synchronize()
                    t_b = time.time()
                    ph_t["fwd_total"] += t_b - t_f
                (out["loss"] * (len(mb) / len(mine))).backward()
                if timing:
                    torch.cuda.synchronize()
                    ph_t["bwd_total"] += time.time() - t_b
            for d, l in zip(mb, out["lm_losses"]):
                ti = types.index(d["type"])
                acc[ti, 0] += float(l)
                acc[ti, 1] += 1
                tok_count += len(d["ids"])
            for ai, k in enumerate(AUX):
                if k in out:
                    aux_acc[ai, 0] += float(out[k])
                    aux_acc[ai, 1] += 1
            n_mb_total += 1
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if timing:
            import hmt2.hmt as hmt_mod
            ph_t.update({k: round(v[0], 3) for k, v in (hmt_mod.PROF or {}).items()})
            ph_t["calls"] = {k: v[1] for k, v in (hmt_mod.PROF or {}).items()}
            ph_t["tokens"] = sum(len(d["ids"]) for mb in mbs for d in mb)
            hmt_mod.PROF = None
            print(f"PROFILE rank{rank} step{step + 1} " + json.dumps(ph_t), flush=True)
        if kprof is not None:
            torch.cuda.synchronize()
            kprof.__exit__(None, None, None)
            ka = kprof.key_averages()
            for key in ("self_device_time_total", "self_cuda_time_total", "device_time_total", "cuda_time_total"):
                try:
                    print("KPROFILE " + key + "\n" + ka.table(sort_by=key, row_limit=45, max_name_column_width=80),
                          flush=True)
                    break
                except Exception as e:  # key names differ across torch versions
                    print("KPROFILE sort key", key, "unavailable:", e, flush=True)
        if (step + 1) % args.log_every == 0 or step == 0:
            dist.all_reduce(acc)
            dist.all_reduce(aux_acc)
            tc = torch.tensor([tok_count], device=device, dtype=torch.float64)
            dist.all_reduce(tc)
            dt = time.time() - t_last
            rec = {"step": step + 1, "lr": opt.param_groups[0]["lr"], "grad_norm": float(gn),
                   "tok_per_s": tc.item() / dt, "sec_per_step": dt / (args.log_every if step else 1),
                   "mem_gb": torch.cuda.max_memory_allocated() / 1e9, "stage1": int(stage1),
                   "micro_batches": n_mb_total}
            for i, t in enumerate(types):
                if acc[i, 1] > 0:
                    rec[f"loss_{t}"] = (acc[i, 0] / acc[i, 1]).item()
            for ai, k in enumerate(AUX):
                if aux_acc[ai, 1] > 0:
                    rec[k] = (aux_acc[ai, 0] / aux_acc[ai, 1]).item()
            log(rec)
            if rank == 0:
                print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)
            acc.zero_()
            aux_acc.zero_()
            tok_count = 0
            n_mb_total = 0
            t_last = time.time()
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            t0 = time.time()
            ev = evaluate(dmodel, val, args, cfg, device, rank, world)
            rec = {"step": step + 1, "eval_sec": time.time() - t0}
            for k, v in ev.items():
                for kk, vv in v.items():
                    rec[f"val/{k}/{kk}"] = vv
            log(rec)
            if rank == 0:
                print("EVAL", json.dumps({k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in ev.items()}), flush=True)
            t_last = time.time()
        if rank == 0 and args.save_every and (step + 1) % args.save_every == 0 and step + 1 < args.steps:
            save(model, args, cfg, ckpt_dir, step + 1)
    if rank == 0:
        save(model, args, cfg, ckpt_dir, args.steps)
    dist.barrier()
    dist.destroy_process_group()


def save(model, args, cfg, ckpt_dir, step):
    if getattr(args, "lora_r", 0):
        # merge LoRA into the base weights so checkpoints load like full fine-tunes
        bb = model.bb
        bb.lm = bb.lm.merge_and_unload()
    sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
    torch.save(sd, os.path.join(ckpt_dir, "model.pt"))
    import subprocess
    sha = subprocess.run(["git", "-C", os.path.dirname(os.path.abspath(__file__)), "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    json.dump({"backbone": args.backbone, "mode": args.mode, "step": step, "swa_window": args.swa_window, "git": sha,
               "git_launch": getattr(args, "git_launch", None),
               "hmt": cfg.to_dict() if args.mode == "hmt" else None, "args": vars(args)},
              open(os.path.join(ckpt_dir, "meta.json"), "w"), indent=1)
    print(f"saved {ckpt_dir} @ step {step}", flush=True)


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    main()
