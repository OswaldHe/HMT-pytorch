"""Fresh LongBench-E confirmation split for the post-hoc q4b_hmt_v24 (built 2027-01-01, before any v2.4 result).

Pool: the LongBench-E dev items of longbench_e_manifest.json that are NOT in dev_small (the tuning subset) and that
share nothing with dev_small or e_test:
  - document: md5(context[:2000]) differs from every dev_small / e_test item of every task
  - question: normalized `input` (if non-empty) differs from every dev_small / e_test question of the same task
From this pool: up to 20 items per task per length bucket (<4K, 4-8K, >=8K words), seed 3. Tasks with fewer than 10
eligible items are dropped (qasper: 1, triviaqa: 0 -- their dev documents are shared with dev_small / e_test).
None of these items has been evaluated by any model before this split was frozen.

  python -m hmt2.longbench_e_confirm   # -> hmt2/longbench_e_confirm.json
"""
import json, os, random
from hmt2.longbench_e_split import ctx_hash, norm_q

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.environ.get("HMT_WORK", "/home/oswaldhe/hmt_work"), "data/longbench/data")
BUCKETS = [(0, 4000), (4000, 8000), (8000, 10 ** 9)]
PER_BUCKET, SEED = 20, 3


def main():
    man = json.load(open(os.path.join(HERE, "longbench_e_manifest.json")))
    small = json.load(open(os.path.join(HERE, "longbench_e_devsmall.json")))["dev_small"]
    rows = {t: {json.loads(l)["_id"]: json.loads(l) for l in open(os.path.join(DATA, f"{t}_e.jsonl"))} for t in man["dev"]}
    used_doc, used_q = set(), {}
    for t in man["dev"]:
        for i in list(small[t]) + list(man["test"][t]):
            r = rows[t][i]
            used_doc.add(ctx_hash(r["context"]))
            if norm_q(r["input"]):
                used_q.setdefault(t, set()).add(norm_q(r["input"]))
    rng = random.Random(SEED)
    out, stats = {}, {}
    for t, ids in man["dev"].items():
        pool = [i for i in ids if i not in set(small[t]) and ctx_hash(rows[t][i]["context"]) not in used_doc
                and not (norm_q(rows[t][i]["input"]) and norm_q(rows[t][i]["input"]) in used_q.get(t, set()))]
        stats[t] = {"pool": len(pool)}
        if len(pool) < 10:
            continue
        sel = []
        for lo, hi in BUCKETS:
            b = sorted(i for i in pool if lo <= rows[t][i]["length"] < hi)
            rng.shuffle(b)
            sel += b[:PER_BUCKET]
        assert not set(sel) & set(man["test"][t]) and not set(sel) & set(small[t])
        out[t] = sel
        stats[t]["selected"] = len(sel)
    json.dump({"rule": __doc__.strip().split("\n\n")[1], "per_bucket": PER_BUCKET, "seed": SEED, "stats": stats,
               "confirm": out}, open(os.path.join(HERE, "longbench_e_confirm.json"), "w"), indent=1)
    print(stats, sum(len(v) for v in out.values()))


if __name__ == "__main__":
    main()
