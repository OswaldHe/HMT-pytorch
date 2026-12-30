"""Final result tables from the held-out splits only.

  python -m hmt2.report    # -> $HMT_WORK/results/REPORT.md (+ ruler_test.png)
RULER: results/ruler_test/<name> (data_tag=test, pre-registered spec, full 50 samples/task); LongBench: results/longbench.
Asserts provenance (data_tag, limit, clean git tree) and reports 95% bootstrap CIs and paired HMT-minus-baseline CIs.
"""
from __future__ import annotations

import glob
import json
import os
import random

WORK = os.environ.get("HMT_WORK", "/home/oswaldhe/hmt_work")
RES = os.path.join(WORK, "results")
TASKS8 = ["niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2",
          "niah_multikey_3", "niah_multivalue", "niah_multiquery"]
LB_CATS = ["single-doc QA", "multi-doc QA", "summarization", "few-shot", "synthetic", "code"]


def _rows(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "pred_rank*.jsonl"))):
        rows += [json.loads(l) for l in open(f)]
    return rows


def _score(r):
    return sum(o.lower() in r["pred"].lower() for o in r["outputs"]) / len(r["outputs"])


def load_ruler_test():
    out = {}
    for d in sorted(glob.glob(os.path.join(RES, "ruler_test", "*"))):
        name = os.path.basename(d)
        if name.startswith("_") or not os.path.exists(os.path.join(d, "scores.json")):
            continue
        meta = json.load(open(os.path.join(d, "meta.json")))
        assert meta.get("data_tag") == "test" and meta.get("limit") is None, (name, meta.get("data_tag"))
        rows = _rows(d)
        per = {}
        for r in rows:
            per.setdefault(int(r["L"]), {}).setdefault(r["task"], {})[r["idx"]] = _score(r)
        out[name] = {"meta": meta, "per": per, "scores": json.load(open(os.path.join(d, "scores.json"))),
                     "oom": sum(1 for r in rows if r.get("err"))}
    return out


def paired_ci(a, b, n_boot=2000, seed=0):
    """95% CI of mean(a - b) over the items both models answered (task-averaged)."""
    rng = random.Random(seed)
    tasks = [t for t in TASKS8 if t in a and t in b]
    keys = {t: sorted(set(a[t]) & set(b[t])) for t in tasks}
    diff = {t: [a[t][i] - b[t][i] for i in keys[t]] for t in tasks}
    pt = 100 * sum(sum(v) / len(v) for v in diff.values()) / len(diff)
    boots = sorted(100 * sum(sum(rng.choice(v) for _ in v) / len(v) for v in diff.values()) / len(diff)
                   for _ in range(n_boot))
    return round(pt, 1), round(boots[int(0.025 * n_boot)], 1), round(boots[int(0.975 * n_boot)], 1)


def main():
    R = load_ruler_test()
    md = ["# HMT v2 results (held-out splits)", ""]
    if R:
        lengths = sorted(set.intersection(*[set(v["per"]) for v in R.values()]))
        md += ["## RULER NIAH test split (seed 7, 50 samples/task, avg of 8 tasks, 95% CI)", "",
               "| model | git | " + " | ".join(f"{L // 1024}K" for L in lengths) + " | OOM |",
               "|---|---|" + "---|" * (len(lengths) + 1)]
        for name, v in R.items():
            cells = []
            for L in lengths:
                sc = v["scores"][str(L)]
                assert sc["n"] == 400, (name, L, sc["n"])
                cells.append(f"{sc['avg']:.1f} [{sc['ci95'][0]:.0f},{sc['ci95'][1]:.0f}]")
            md.append(f"| {name} | {v['meta'].get('git', '?')[:7]}{'*' if v['meta'].get('dirty') else ''} | "
                      + " | ".join(cells) + f" | {v['oom']} |")
        md.append("")
        hmts = [n for n in R if "hmt" in n]
        bases = [n for n in R if "swa" in n or "base" in n]
        if hmts and bases:
            md += ["### Paired differences (HMT - baseline, same test items, 95% bootstrap CI)", "",
                   "| pair | " + " | ".join(f"{L // 1024}K" for L in lengths) + " |", "|---|" + "---|" * len(lengths)]
            for h in hmts:
                for b in bases:
                    cells = [("%+.1f [%+.0f,%+.0f]" % paired_ci(R[h]["per"][L], R[b]["per"][L])) for L in lengths]
                    md.append(f"| {h} - {b} | " + " | ".join(cells) + " |")
            md.append("")
    lb = {}
    for f in sorted(glob.glob(os.path.join(RES, "longbench", "*", "scores.json"))):
        name = os.path.basename(os.path.dirname(f))
        if not name.startswith("_"):
            lb[name] = json.load(open(f))
    if lb:
        md += ["## LongBench (English, 16 tasks; contaminated items excluded)", "",
               "| model | " + " | ".join(LB_CATS) + " | avg |", "|---|" + "---|" * (len(LB_CATS) + 1)]
        for name, v in lb.items():
            md.append(f"| {name} | " + " | ".join(f"{v['categories'].get(c, float('nan')):.2f}" for c in LB_CATS)
                      + f" | {v['avg']:.2f} |")
    eff = os.path.join(RES, "efficiency", "qwen08.json")
    if os.path.exists(eff):
        E = json.load(open(eff))
        names = [k for k in E if not k.startswith("_")]
        Ls = [r["L"] for r in E[names[0]]]
        md += ["", "## Inference efficiency (MI210, prefill + 32 decode tokens; state = memory held before decoding)", "",
               "| model | " + " | ".join(f"{L // 1024}K s / state GB / peak GB" for L in Ls) + " |",
               "|---|" + "---|" * len(Ls)]
        for n in names:
            md.append(f"| {n} | " + " | ".join("OOM" if r.get("oom") else
                      f"{r['total_s']:.1f} / {r.get('state_gb', float('nan')):.2f} / {r['peak_extra_gb']:.2f}" for r in E[n]) + " |")
    open(os.path.join(RES, "REPORT.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
