"""Fresh LongBench-E split for post-hoc checks (items never used in any earlier evaluation).

LongBench-E (THUDM, same source datasets, length-balanced) shares many items with LongBench v1. An E item is kept only if
  1. its document is not a LongBench v1 document: md5(context[:2000]) differs from every item of every v1 task
     (catches the same paper/article reused with another question, and cross-task reuse);
  2. its question is not a v1 question of the same task (normalized `input`; tasks whose input is empty are covered by 1)
     -- e.g. trec/triviaqa reuse v1 test questions with a different few-shot context;
  3. it is not contaminated by training data: five 12-word probes from the context, none found in LongAlign-10k.
     (PG19, the other training source, is books; no LongBench-E task draws on books, so it is not screened.)
multifieldqa_en is dropped (all its E items are in v1). The survivors are split by LongBench-E's length buckets
(<4K, 4-8K, >=8K words); per task and bucket, N_TEST items drawn with a fixed seed form the test split, the rest the dev
split (the only items any tuning may look at). Writes hmt2/longbench_e_manifest.json, committed before any evaluation.
v1 of this split (2027-01-01 00:20, never used) took the first 100 per task in file order -- almost all <4K words, and it
missed question-level overlap; replaced after review before any evaluation.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import random
import re

WORK = os.environ.get("HMT_WORK", "/home/oswaldhe/hmt_work")
D = os.path.join(WORK, "data/longbench/data")
TASKS = ["qasper", "hotpotqa", "2wikimqa", "gov_report", "multi_news", "trec", "triviaqa", "samsum",
         "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]
V1 = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique", "gov_report", "qmsum",
      "multi_news", "trec", "triviaqa", "samsum", "passage_count", "passage_retrieval_en", "lcc", "repobench-p"]
BUCKETS = [(0, 4000), (4000, 8000), (8000, 10 ** 9)]
N_TEST = 25
NGRAM = 12


def words(t):
    return re.findall(r"\w+", t.lower())


def ctx_hash(t):
    return hashlib.md5(t[:2000].encode()).hexdigest()


def norm_q(t):
    return re.sub(r"\s+", " ", t.strip().lower())


def main():
    v1_ctx, v1_q = set(), {}
    for t in V1:
        for line in open(os.path.join(D, f"{t}.jsonl")):
            r = json.loads(line)
            v1_ctx.add(ctx_hash(r["context"]))
            v1_q.setdefault(t, set()).add(norm_q(r["input"]))
    rng = random.Random(0)
    cand, stats = {}, {}
    probes = {}  # first word -> list of (task, _id, 12-gram)
    for t in TASKS:
        rows = [json.loads(line) for line in open(os.path.join(D, f"{t}_e.jsonl"))]
        fresh = [r for r in rows if ctx_hash(r["context"]) not in v1_ctx
                 and not (norm_q(r["input"]) and norm_q(r["input"]) in v1_q[t])]
        cand[t] = fresh
        stats[t] = {"e_items": len(rows), "fresh": len(fresh)}
        for r in fresh:
            w = words(r["context"])
            if len(w) < NGRAM + 1:
                continue
            for _ in range(5):
                i = rng.randrange(0, len(w) - NGRAM)
                g = tuple(w[i:i + NGRAM])
                probes.setdefault(g[0], []).append((t, r["_id"], g))
    la_file = glob.glob(os.path.join(WORK, "hf_cache/hub/datasets--zai-org--LongAlign-10k/snapshots/*/long.jsonl"))[0]
    hit, n_docs = set(), 0
    for line in open(la_file):
        d = json.loads(line)
        w = words(" ".join(m.get("content", "") for m in d.get("messages", [])))
        n_docs += 1
        for i in range(len(w) - NGRAM + 1):
            lst = probes.get(w[i])
            if lst is None:
                continue
            g = tuple(w[i:i + NGRAM])
            for t, _id, pg in lst:
                if pg == g:
                    hit.add((t, _id))
    sel = random.Random(1)
    man = {"source": "THUDM/LongBench data.zip, *_e.jsonl", "rule": __doc__.strip(), "longalign_docs_scanned": n_docs,
           "contaminated": sorted(f"{t}:{i}" for t, i in hit), "buckets_words": BUCKETS, "test": {}, "dev": {},
           "stats": stats}
    for t in TASKS:
        ok = [r for r in cand[t] if (t, r["_id"]) not in hit]
        test, dev, by_b = [], [], []
        for lo, hi in BUCKETS:
            b = [r["_id"] for r in ok if lo <= r["length"] < hi]
            sel.shuffle(b)
            test += b[:N_TEST]
            dev += b[N_TEST:]
            by_b.append(min(N_TEST, len(b)))
        man["test"][t], man["dev"][t] = test, dev
        stats[t].update(contaminated=sum(1 for r in cand[t] if (t, r["_id"]) in hit), test=len(test), dev=len(dev),
                        test_by_bucket=by_b)
        print(t, stats[t], flush=True)
    json.dump(man, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "longbench_e_manifest.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
