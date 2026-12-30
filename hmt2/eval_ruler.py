"""RULER NIAH evaluation (8 NIAH tasks of RULER, data generated with RULER's own niah.py).

  # data (once per tokenizer)
  python -m hmt2.eval_ruler prepare --tokenizer Qwen/Qwen3.5-0.8B-Base --lengths 4096 8192 ... --num_samples 50
  # predictions (one process per GPU)
  python -m hmt2.eval_ruler run --spec '{"backbone": "Qwen/Qwen3.5-0.8B-Base", "mode": "base"}' --out DIR --rank r --world 4
  # scores
  python -m hmt2.eval_ruler score --out DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

WORK = os.environ.get("HMT_WORK", "/home/oswaldhe/hmt_work")
RULER = os.path.join(WORK, "ext/RULER/scripts/data/synthetic")
TASKS8 = ["niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2",
          "niah_multikey_3", "niah_multivalue", "niah_multiquery"]
TASK_ARGS = {
    "niah_single_1": dict(type_haystack="noise", type_needle_k="words", type_needle_v="numbers", num_needle_k=1, num_needle_v=1, num_needle_q=1),
    "niah_single_2": dict(type_haystack="essay", type_needle_k="words", type_needle_v="numbers", num_needle_k=1, num_needle_v=1, num_needle_q=1),
    "niah_single_3": dict(type_haystack="essay", type_needle_k="words", type_needle_v="uuids", num_needle_k=1, num_needle_v=1, num_needle_q=1),
    "niah_multikey_1": dict(type_haystack="essay", type_needle_k="words", type_needle_v="numbers", num_needle_k=4, num_needle_v=1, num_needle_q=1),
    "niah_multikey_2": dict(type_haystack="needle", type_needle_k="words", type_needle_v="numbers", num_needle_k=1, num_needle_v=1, num_needle_q=1),
    "niah_multikey_3": dict(type_haystack="needle", type_needle_k="uuids", type_needle_v="uuids", num_needle_k=1, num_needle_v=1, num_needle_q=1),
    "niah_multivalue": dict(type_haystack="essay", type_needle_k="words", type_needle_v="numbers", num_needle_k=1, num_needle_v=4, num_needle_q=1),
    "niah_multiquery": dict(type_haystack="essay", type_needle_k="words", type_needle_v="numbers", num_needle_k=4, num_needle_v=1, num_needle_q=4),
}
TEMPLATE = ("Some special magic {type_needle_v} are hidden within the following text. Make sure to memorize it. "
            "I will quiz you about the {type_needle_v} afterwards.\n{context}\nWhat are all the special magic "
            "{type_needle_v} for {query} mentioned in the provided text?")
ANSWER_PREFIX = " The special magic {type_needle_v} for {query} mentioned in the provided text are"
TOKENS_TO_GENERATE = 128


def data_root(tokenizer, tag=""):
    """tag "" = development set (seed 42, used while designing); tag "test" = held-out test set (frozen methods only)."""
    return os.path.join(WORK, "data/ruler" + (f"_{tag}" if tag else ""), tokenizer.replace("/", "__"))


def prepare(args):
    root = data_root(args.tokenizer, args.data_tag)
    for L in args.lengths:
        for t in args.tasks:
            out = os.path.join(root, str(L), t, "validation.jsonl")
            if os.path.exists(out) and sum(1 for _ in open(out)) >= args.num_samples:
                continue
            cmd = [sys.executable, os.path.join(RULER, "niah.py"), "--save_dir", os.path.join(root, str(L)),
                   "--save_name", t, "--tokenizer_path", args.tokenizer, "--tokenizer_type", "hf",
                   "--max_seq_length", str(L), "--tokens_to_generate", str(TOKENS_TO_GENERATE),
                   "--num_samples", str(args.num_samples), "--random_seed", str(args.seed),
                   "--template", TEMPLATE + ANSWER_PREFIX]
            for k, v in TASK_ARGS[t].items():
                cmd += [f"--{k}", str(v)]
            t0 = time.time()
            r = subprocess.run(cmd, cwd=RULER, capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stderr[-3000:])
                raise RuntimeError(f"niah.py failed for {t} {L}")
            print(f"prepared {t} L={L} in {time.time() - t0:.0f}s", flush=True)


def load_samples(root, lengths, tasks, limit=None):
    items = []
    for L in lengths:
        for t in tasks:
            f = os.path.join(root, str(L), t, "validation.jsonl")
            with open(f) as fh:
                for j, line in enumerate(fh):
                    if limit is not None and j >= limit:
                        break
                    d = json.loads(line)
                    items.append({"task": t, "L": L, "idx": d["index"], "input": d["input"] + d["answer_prefix"],
                                  "outputs": d["outputs"]})
    return items


def run(args):
    import torch
    from hmt2.infer import EvalModel
    spec = resolve_spec(args)
    tok_name = args.tokenizer or spec.get("backbone")
    if args.prereg:
        assert args.data_tag.startswith("test"), "pre-registered specs are evaluated on held-out test splits"
    if spec.get("ckpt") and not args.tokenizer:
        tok_name = json.load(open(os.path.join(spec["ckpt"], "meta.json")))["backbone"]
    items = load_samples(data_root(tok_name, args.data_tag), args.lengths, args.tasks, args.limit)
    # longest first, round-robin across ranks for balance
    items.sort(key=lambda d: (-d["L"], d["task"], d["idx"]))
    mine = items[args.rank::args.world]
    os.makedirs(args.out, exist_ok=True)
    out_f = os.path.join(args.out, f"pred_rank{args.rank}.jsonl")
    done = set()
    if os.path.exists(out_f):
        for line in open(out_f):
            d = json.loads(line)
            done.add((d["task"], d["L"], d["idx"]))
    model = EvalModel(spec)
    if args.rank == 0:
        from hmt2.infer import run_meta
        json.dump({**run_meta(model), "data_tag": args.data_tag, "lengths": args.lengths, "limit": args.limit},
                  open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    episodic = model.mode == "hmt" and getattr(model.model.cfg, "episodic_topk", 0) > 0
    todo = [d for d in mine if (d["task"], d["L"], d["idx"]) not in done]
    hmt_mode = spec.get("mode") == "hmt"
    batches, cur, cur_tok = [], [], 0
    for d in todo:
        est = min(d["L"], 8192) if hmt_mode else min(d["L"], spec.get("max_len") or d["L"])
        if cur and (len(cur) >= args.max_bs or cur_tok + est > args.batch_tokens):
            batches.append(cur)
            cur, cur_tok = [], 0
        cur.append(d)
        cur_tok += est
    if cur:
        batches.append(cur)
    t0, n = time.time(), 0
    with open(out_f, "a") as fh:
        for bt in batches:
            ts = time.time()
            try:
                res = model.generate_batch([d["input"] for d in bt], TOKENS_TO_GENERATE)
                errs = [None] * len(bt)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                res, errs = [], []
                for d in bt:
                    try:
                        res.append(model.generate(d["input"], TOKENS_TO_GENERATE))
                        errs.append(None)
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        res.append(("", -1))
                        errs.append("OOM")
            dt = (time.time() - ts) / len(bt)
            rec = getattr(model, "last_recalled", None) or [None] * len(bt)
            if len(rec) != len(bt) or not episodic:
                rec = [None] * len(bt)
            for d, (pred, nin), err, rt in zip(bt, res, errs, rec):
                row = {"task": d["task"], "L": d["L"], "idx": d["idx"], "pred": pred, "outputs": d["outputs"],
                       "n_in": nin, "sec": round(dt, 2), "err": err}
                if rt is not None:
                    row["recall_hit"] = sum(o.lower() in rt.lower() for o in d["outputs"]) / len(d["outputs"])
                fh.write(json.dumps(row) + "\n")
            fh.flush()
            n += len(bt)
            print(f"[rank {args.rank}] {n}/{len(todo)} done, {time.time() - t0:.0f}s", flush=True)
    print(f"[rank {args.rank}] finished {n} in {time.time() - t0:.0f}s", flush=True)


def string_match_all(preds, refs):
    return sum(sum(1.0 if r.lower() in p.lower() else 0.0 for r in ref) / len(ref) for p, ref in zip(preds, refs)) / max(len(preds), 1) * 100


def score(args):
    rows = []
    for f in sorted(glob.glob(os.path.join(args.out, "pred_rank*.jsonl"))):
        rows += [json.loads(l) for l in open(f)]
    res = {}
    for r in rows:
        res.setdefault(r["L"], {}).setdefault(r["task"], []).append(r)
    table = {}
    for L in sorted(res):
        table[L] = {}
        for t in TASKS8:
            if t in res[L]:
                rr = res[L][t]
                table[L][t] = round(string_match_all([x["pred"] for x in rr], [x["outputs"] for x in rr]), 2)
        vals = [v for v in table[L].values()]
        table[L]["avg"] = round(sum(vals) / max(len(vals), 1), 2)
        # 95% bootstrap CI of the task-averaged score (resampling samples within each task)
        import random as _r
        rng = _r.Random(0)
        per = {t: [sum(1.0 if o.lower() in x["pred"].lower() else 0.0 for o in x["outputs"]) / len(x["outputs"])
                   for x in res[L][t]] for t in TASKS8 if t in res[L]}
        boots = []
        for _ in range(1000):
            boots.append(100 * sum(sum(rng.choice(v) for _ in v) / len(v) for v in per.values()) / len(per))
        boots.sort()
        table[L]["ci95"] = [round(boots[25], 1), round(boots[974], 1)]
        table[L]["n"] = sum(len(v) for v in res[L].values())
        table[L]["oom"] = sum(1 for v in res[L].values() for x in v if x.get("err"))
        hits = [x["recall_hit"] for v in res[L].values() for x in v if "recall_hit" in x]
        if hits:
            table[L]["recall_hit"] = round(100 * sum(hits) / len(hits), 1)
    json.dump(table, open(os.path.join(args.out, "scores.json"), "w"), indent=1)
    hdr = "L".ljust(8) + "".join(t.replace("niah_", "")[:9].rjust(10) for t in TASKS8) + "avg".rjust(8) + "n".rjust(6)
    print(hdr)
    for L in sorted(table):
        print(str(L).ljust(8) + "".join(f"{table[L].get(t, float('nan')):10.1f}" for t in TASKS8) + f"{table[L]['avg']:8.1f}{table[L]['n']:6d}"
              + (f"  recall_hit {table[L]['recall_hit']}" if "recall_hit" in table[L] else ""))
    return table


def FINAL_REQUIRES_PREREG(args):
    return args.data_tag.startswith("test")


def resolve_spec(args):
    """Final (test / LongBench) evaluations must use a pre-registered spec (hmt2/preregistered.json)."""
    prereg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "preregistered.json")))
    if args.prereg:
        return prereg[args.prereg]
    if FINAL_REQUIRES_PREREG(args):
        raise SystemExit("final evaluation requires --prereg NAME (ad-hoc --spec refused)")
    return json.loads(args.spec)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "run", "score"])
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--lengths", type=int, nargs="+", default=[4096, 8192, 16384, 32768, 65536, 131072])
    p.add_argument("--tasks", nargs="+", default=TASKS8)
    p.add_argument("--num_samples", type=int, default=50)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--spec", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--prereg", default=None, help="name of a frozen spec in hmt2/preregistered.json")
    p.add_argument("--max_bs", type=int, default=16)
    p.add_argument("--batch_tokens", type=int, default=160000)
    p.add_argument("--data_tag", default="", help='"" = dev set (seed 42); "test" = held-out test set')
    args = p.parse_args()
    {"prepare": prepare, "run": run, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
