"""Round-2 LongBench-E splits (built 2027-01-02, before any round-2 experiment).

Pool: LongBench-E dev items (longbench_e_manifest.json) not in dev_small or e_confirm, sharing no document prefix
(md5(context[:2000])) with any dev_small / e_test / e_confirm item of any task, and no normalized question with them
(same task). Tasks with fewer than 30 eligible items are dropped (qasper 1, trec 7, triviaqa 0).
  confirm2: up to 20 items per task per length bucket (<4K, 4-8K, >=8K words), seed 4 -- the acceptance split for
            round-2 changes; evaluated once per pre-registered spec, never used for tuning.
  dev2:     the rest of the pool -- tuning only (together with dev_small).

  python -m hmt2.longbench_e_round2   # -> hmt2/longbench_e_round2.json
"""
import json, os, random
from hmt2.longbench_e_split import ctx_hash, norm_q

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.environ.get("HMT_WORK", "/home/oswaldhe/hmt_work"), "data/longbench/data")
BUCKETS = [(0, 4000), (4000, 8000), (8000, 10 ** 9)]
PER_BUCKET, SEED, MIN_POOL = 20, 4, 30


def main():
    man = json.load(open(os.path.join(HERE, "longbench_e_manifest.json")))
    small = json.load(open(os.path.join(HERE, "longbench_e_devsmall.json")))["dev_small"]
    conf = json.load(open(os.path.join(HERE, "longbench_e_confirm.json")))["confirm"]
    rows = {t: {json.loads(l)["_id"]: json.loads(l) for l in open(os.path.join(DATA, f"{t}_e.jsonl"))} for t in man["dev"]}
    used_doc, used_q = set(), {}
    for t in man["dev"]:
        for i in list(small[t]) + list(man["test"][t]) + list(conf.get(t, [])):
            r = rows[t][i]
            used_doc.add(ctx_hash(r["context"]))
            if norm_q(r["input"]):
                used_q.setdefault(t, set()).add(norm_q(r["input"]))
    rng = random.Random(SEED)
    c2, d2, stats = {}, {}, {}
    for t, ids in man["dev"].items():
        taken = set(small[t]) | set(conf.get(t, []))
        pool = [i for i in ids if i not in taken and ctx_hash(rows[t][i]["context"]) not in used_doc
                and not (norm_q(rows[t][i]["input"]) and norm_q(rows[t][i]["input"]) in used_q.get(t, set()))]
        stats[t] = {"pool": len(pool)}
        if len(pool) < MIN_POOL:
            continue
        sel = []
        for lo, hi in BUCKETS:
            b = sorted(i for i in pool if lo <= rows[t][i]["length"] < hi)
            rng.shuffle(b)
            sel += b[:PER_BUCKET]
        # documents of confirm2 items may not appear in dev2 either
        cdoc = {ctx_hash(rows[t][i]["context"]) for i in sel}
        c2[t] = sel
        d2[t] = [i for i in pool if i not in set(sel) and ctx_hash(rows[t][i]["context"]) not in cdoc]
        stats[t].update(confirm2=len(c2[t]), dev2=len(d2[t]))
    json.dump({"rule": __doc__.strip().split("\n\n")[1], "per_bucket": PER_BUCKET, "seed": SEED, "stats": stats,
               "confirm2": c2, "dev2": d2}, open(os.path.join(HERE, "longbench_e_round2.json"), "w"), indent=1)
    print(stats, sum(map(len, c2.values())), sum(map(len, d2.values())))


if __name__ == "__main__":
    main()
