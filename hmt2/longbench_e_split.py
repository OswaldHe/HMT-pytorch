"""Fresh LongBench-E split for post-hoc checks (items never used in any earlier evaluation).

LongBench-E (THUDM, same source datasets, length-balanced) shares many items with LongBench. This keeps only items that are
  1. not in LongBench (md5 of context[:2000] + question differs from every LongBench item of the task),
  2. not contaminated by training data: five 12-word probes from the context, none found in LongAlign-10k (the only
     training source that shares domains with these tasks; PG19 books are not a source of any LongBench-E task),
and takes the first N per task in file order (multifieldqa_en is dropped: all its E items are in LongBench).
Writes hmt2/longbench_e_manifest.json (task -> list of _id), to be committed before any evaluation on it.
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
N_PER_TASK = 100
NGRAM = 12


def words(t):
    return re.findall(r"\w+", t.lower())


def main():
    h = lambda r: hashlib.md5((r["context"][:2000] + "||" + r["input"]).encode()).hexdigest()
    rng = random.Random(0)
    cand = {}
    probes = {}  # anchor word -> list of (task, _id, tuple of words)
    for t in TASKS:
        seen = {h(json.loads(l)) for l in open(os.path.join(D, f"{t}.jsonl"))}
        rows = [json.loads(l) for l in open(os.path.join(D, f"{t}_e.jsonl"))]
        fresh = [r for r in rows if h(r) not in seen]
        cand[t] = fresh
        for r in fresh:
            w = words(r["context"])
            if len(w) < NGRAM + 1:
                continue
            for _ in range(5):
                i = rng.randrange(0, len(w) - NGRAM)
                g = tuple(w[i:i + NGRAM])
                probes.setdefault(g[0], []).append((t, r["_id"], g))
    la_file = glob.glob(os.path.join(WORK, "hf_cache/hub/datasets--zai-org--LongAlign-10k/snapshots/*/long.jsonl"))[0]
    hit = set()
    n_docs = 0
    for line in open(la_file):
        d = json.loads(line)
        text = " ".join(m.get("content", "") for m in d.get("messages", [])) if "messages" in d else json.dumps(d)
        w = words(text)
        n_docs += 1
        for i in range(len(w) - NGRAM + 1):
            lst = probes.get(w[i])
            if lst is None:
                continue
            g = tuple(w[i:i + NGRAM])
            for t, _id, pg in lst:
                if pg == g:
                    hit.add((t, _id))
    man = {"source": "THUDM/LongBench data.zip, *_e.jsonl", "rule": __doc__.strip(), "longalign_docs_scanned": n_docs,
           "contaminated": sorted(f"{t}:{i}" for t, i in hit), "tasks": {}}
    for t in TASKS:
        keep = [r["_id"] for r in cand[t] if (t, r["_id"]) not in hit][:N_PER_TASK]
        man["tasks"][t] = keep
        print(f"{t:22s} fresh {len(cand[t]):4d} contaminated {sum(1 for r in cand[t] if (t, r['_id']) in hit):3d} "
              f"kept {len(keep)}", flush=True)
    json.dump(man, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "longbench_e_manifest.json"), "w"),
              indent=1)


if __name__ == "__main__":
    main()
