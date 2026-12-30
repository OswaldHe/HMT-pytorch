"""LongBench (v1, English) evaluation following THUDM/LongBench pred.py / eval.py.

Base models: raw prompts (no chat template), greedy decoding, dataset-specific max_new_tokens,
samsum stops at a newline, middle truncation to max_len for the full-context baseline.

  python -m hmt2.eval_longbench run --spec '{...}' --out DIR --rank r --world 4
  python -m hmt2.eval_longbench score --out DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.environ.get("HMT_WORK", "/home/oswaldhe/hmt_work")
DATA = os.path.join(WORK, "data/longbench/data")
EN_TASKS = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique", "gov_report", "qmsum",
            "multi_news", "trec", "triviaqa", "samsum", "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]
# LongBench items whose documents also occur in the LongAlign-10k training data (found by the reward-hacking review:
# 12-word probe matches). They are excluded from all reported scores.
CONTAMINATED = {("multifieldqa_en", 33), ("multifieldqa_en", 42), ("multifieldqa_en", 99), ("multifieldqa_en", 110),
                ("multifieldqa_en", 138),
                # narrativeqa stories overlapping the PG19 train shards used for the PG19 / synthetic training data
                ("narrativeqa", 154), ("narrativeqa", 171), ("narrativeqa", 183), ("narrativeqa", 186),
                ("narrativeqa", 190), ("narrativeqa", 196)}
CATEGORIES = {
    "single-doc QA": ["narrativeqa", "qasper", "multifieldqa_en"],
    "multi-doc QA": ["hotpotqa", "2wikimqa", "musique"],
    "summarization": ["gov_report", "qmsum", "multi_news"],
    "few-shot": ["trec", "triviaqa", "samsum"],
    "synthetic": ["passage_count", "passage_retrieval_en"],
    "code": ["lcc", "repobench-p"],
}


def load_task(task, limit=None):
    rows = [json.loads(l) for l in open(os.path.join(DATA, f"{task}.jsonl"))]
    for i, r in enumerate(rows):
        r["_idx"] = i
    return rows[:limit] if limit else rows


def run(args):
    import torch
    from hmt2.infer import EvalModel
    prompts = json.load(open(os.path.join(HERE, "longbench/dataset2prompt.json")))
    maxlen = json.load(open(os.path.join(HERE, "longbench/dataset2maxlen.json")))
    spec = resolve_spec(args)
    model = EvalModel(spec)
    os.makedirs(args.out, exist_ok=True)
    if args.rank == 0:
        from hmt2.infer import run_meta
        json.dump(run_meta(model), open(os.path.join(args.out, "meta.json"), "w"), indent=1)
    items = []
    for t in args.tasks:
        for r in load_task(t, args.limit):
            items.append((t, r))
    items.sort(key=lambda x: -x[1]["length"])
    mine = items[args.rank::args.world]
    os.makedirs(args.out, exist_ok=True)
    out_f = os.path.join(args.out, f"pred_rank{args.rank}.jsonl")
    done = set()
    if os.path.exists(out_f):
        for line in open(out_f):
            d = json.loads(line)
            done.add((d["task"], d["idx"]))
    nl = model.tok.encode("\n", add_special_tokens=False)[-1]
    todo = [(t, r) for t, r in mine if (t, r["_idx"]) not in done]
    todo.sort(key=lambda x: (x[0], -len(x[1]["context"])))
    batches, cur, cur_tok = [], [], 0
    hmt_mode = spec.get("mode") == "hmt"
    for t, r in todo:
        est = len(prompts[t].format(**r)) // 3 + maxlen[t]
        if hmt_mode:
            est = min(est, 8192)
        elif spec.get("max_len"):
            est = min(est, spec["max_len"] + maxlen[t])
        if cur and (cur[0][0] != t or len(cur) >= args.max_bs or cur_tok + est > args.batch_tokens):
            batches.append(cur)
            cur, cur_tok = [], 0
        cur.append((t, r))
        cur_tok += est
    if cur:
        batches.append(cur)
    t0, n = time.time(), 0
    with open(out_f, "a") as fh:
        for bt in batches:
            t = bt[0][0]
            ts = time.time()
            texts = [prompts[t].format(**r) for _, r in bt]
            try:
                res = model.generate_batch(texts, maxlen[t], stop_ids=(nl,) if t == "samsum" else ())
                err = None
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                res = []
                for x in texts:  # fall back to one-by-one
                    try:
                        res.append(model.generate(x, maxlen[t], stop_ids=(nl,) if t == "samsum" else ()))
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        res.append(("", -1))
                err = "OOM-batch"
            dt = (time.time() - ts) / len(bt)
            for (_, r), (pred, nin) in zip(bt, res):
                fh.write(json.dumps({"task": t, "idx": r["_idx"], "pred": pred, "answers": r["answers"],
                                     "all_classes": r["all_classes"], "length": r["length"], "n_in": nin,
                                     "sec": round(dt, 2), "err": err if nin < 0 else None}, ensure_ascii=False) + "\n")
            fh.flush()
            n += len(bt)
            print(f"[rank {args.rank}] {n}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    print(f"[rank {args.rank}] finished {n} in {time.time() - t0:.0f}s", flush=True)


def score(args):
    import sys
    sys.path.insert(0, os.path.join(HERE, "longbench"))
    from metrics import (qa_f1_score, rouge_score, classification_score, retrieval_score, count_score,
                         code_sim_score)
    d2m = {"narrativeqa": qa_f1_score, "qasper": qa_f1_score, "multifieldqa_en": qa_f1_score,
           "hotpotqa": qa_f1_score, "2wikimqa": qa_f1_score, "musique": qa_f1_score, "gov_report": rouge_score,
           "qmsum": rouge_score, "multi_news": rouge_score, "trec": classification_score,
           "triviaqa": qa_f1_score, "samsum": rouge_score, "passage_retrieval_en": retrieval_score,
           "passage_count": count_score, "lcc": code_sim_score, "repobench-p": code_sim_score}
    rows = []
    for f in sorted(glob.glob(os.path.join(args.out, "pred_rank*.jsonl"))):
        rows += [json.loads(l) for l in open(f)]
    by = {}
    for r in rows:
        if (r["task"], r["idx"]) in CONTAMINATED:
            continue
        by.setdefault(r["task"], []).append(r)
    res = {}
    for t in EN_TASKS:
        if t not in by:
            continue
        tot = 0.0
        for r in by[t]:
            pred = r["pred"]
            if t in ["trec", "triviaqa", "samsum", "lsht"]:
                pred = pred.lstrip("\n").split("\n")[0]
            s = 0.0
            for gt in r["answers"]:
                s = max(s, d2m[t](pred, gt, all_classes=r["all_classes"]))
            tot += s
        res[t] = round(100 * tot / len(by[t]), 2)
    cats = {}
    for c, ts in CATEGORIES.items():
        v = [res[t] for t in ts if t in res]
        if v:
            cats[c] = round(sum(v) / len(v), 2)
    out = {"tasks": res, "categories": cats, "avg": round(sum(res.values()) / max(len(res), 1), 2),
           "n": {t: len(by[t]) for t in by}, "oom": sum(1 for r in rows if r.get("err"))}
    json.dump(out, open(os.path.join(args.out, "scores.json"), "w"), indent=1)
    for t, v in res.items():
        print(f"{t:22s}{v:7.2f}  (n={len(by[t])})")
    print("categories:", cats)
    print("AVG", out["avg"], "OOM", out["oom"])
    return out


def FINAL_REQUIRES_PREREG(args):
    return not args.dev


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
    p.add_argument("cmd", choices=["run", "score"])
    p.add_argument("--tasks", nargs="+", default=EN_TASKS)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--spec", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--dev", action="store_true", help="debug runs with an ad-hoc spec (not reportable)")
    p.add_argument("--prereg", default=None, help="name of a frozen spec in hmt2/preregistered.json")
    p.add_argument("--max_bs", type=int, default=16)
    p.add_argument("--batch_tokens", type=int, default=160000)
    args = p.parse_args()
    {"run": run, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
