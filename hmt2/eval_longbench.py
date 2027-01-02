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


E_BUCKETS = [(0, 4000), (4000, 8000), (8000, 10 ** 9)]  # LongBench-E length buckets (words)


def e_manifest():
    return json.load(open(os.path.join(HERE, "longbench_e_manifest.json")))


def load_task(task, limit=None, split="v1"):
    """split v1: LongBench v1 file. e_test / e_dev: the fresh LongBench-E items of hmt2/longbench_e_manifest.json
    (_idx = line number in the *_e.jsonl file, a different index space from v1)."""
    if split == "v1":
        rows = [json.loads(l) for l in open(os.path.join(DATA, f"{task}.jsonl"))]
        for i, r in enumerate(rows):
            r["_idx"] = i
        return rows[:limit] if limit else rows
    if split == "e_devsmall":
        keep = set(json.load(open(os.path.join(HERE, "longbench_e_devsmall.json")))["dev_small"][task])
    elif split == "e_confirm":
        keep = set(json.load(open(os.path.join(HERE, "longbench_e_confirm.json")))["confirm"][task])
    elif split in ("e_confirm2", "e_dev2"):
        keep = set(json.load(open(os.path.join(HERE, "longbench_e_round2.json")))[split[2:]][task])
    else:
        keep = set(e_manifest()[split[2:]][task])
    rows = []
    for i, line in enumerate(open(os.path.join(DATA, f"{task}_e.jsonl"))):
        r = json.loads(line)
        if r["_id"] in keep:
            r["_idx"] = i
            rows.append(r)
    assert len(rows) == len(keep), (task, len(rows), len(keep))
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
    for t in task_list(args):
        for r in load_task(t, args.limit, args.split):
            items.append((t, r))
    if args.rank == 0:
        json.dump({"split": args.split, "tasks": task_list(args), "n": len(items)},
                  open(os.path.join(args.out, "split.json"), "w"))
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
        if args.split == "v1" and (r["task"], r["idx"]) in CONTAMINATED:  # v1 indices only
            continue
        by.setdefault(r["task"], []).append(r)
    res, per_item = {}, {}
    for t in task_list(args):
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
            per_item[(t, r["idx"])] = (s, r["length"])
        res[t] = round(100 * tot / len(by[t]), 2)
    buckets = {}
    if args.split != "v1":  # LongBench-E reporting: task-averaged score within each length bucket
        for lo, hi in E_BUCKETS:
            tv = []
            for t in res:
                v = [sc for (tt, _), (sc, ln) in per_item.items() if tt == t and lo <= ln < hi]
                if v:
                    tv.append(100 * sum(v) / len(v))
            if tv:
                buckets[f"{lo // 1000}-{hi // 1000 if hi < 10 ** 9 else 'inf'}k"] = round(sum(tv) / len(tv), 2)
    cats = {}
    for c, ts in CATEGORIES.items():
        v = [res[t] for t in ts if t in res]
        if v:
            cats[c] = round(sum(v) / len(v), 2)
    out = {"split": args.split, "tasks": res, "categories": cats, "avg": round(sum(res.values()) / max(len(res), 1), 2),
           "buckets": buckets, "n": {t: len(by[t]) for t in by}, "oom": sum(1 for r in rows if r.get("err"))}
    json.dump(out, open(os.path.join(args.out, "scores.json"), "w"), indent=1)
    for t, v in res.items():
        print(f"{t:22s}{v:7.2f}  (n={len(by[t])})")
    print("categories:", cats)
    print("AVG", out["avg"], "OOM", out["oom"], "buckets", buckets)
    return out


def task_list(args):
    if args.tasks:
        return args.tasks
    if args.split == "e_confirm":
        return list(json.load(open(os.path.join(HERE, "longbench_e_confirm.json")))["confirm"].keys())
    if args.split in ("e_confirm2", "e_dev2"):
        return list(json.load(open(os.path.join(HERE, "longbench_e_round2.json")))[args.split[2:]].keys())
    return EN_TASKS if args.split == "v1" else list(e_manifest()["test"].keys())


REPORTABLE_SPLITS = ("v1", "e_test", "e_confirm", "e_confirm2")


def FINAL_REQUIRES_PREREG(args):
    if args.dev and args.split in REPORTABLE_SPLITS:
        raise SystemExit(f"--dev (ad-hoc spec) is refused on the reportable split {args.split}; use e_dev / e_devsmall")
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
    p.add_argument("--tasks", nargs="+", default=None)
    p.add_argument("--split", default="v1", choices=["v1", "e_test", "e_dev", "e_devsmall", "e_confirm", "e_confirm2", "e_dev2"],
                   help="v1 = LongBench; e_test / e_dev = fresh LongBench-E items (hmt2/longbench_e_manifest.json)")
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
