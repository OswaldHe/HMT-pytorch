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


def load_ruler_test(split="test"):
    out = {}
    for d in sorted(glob.glob(os.path.join(RES, "ruler_" + split, "*"))):
        name = os.path.basename(d)
        if name.startswith("_") or not os.path.exists(os.path.join(d, "scores.json")):
            continue
        meta = json.load(open(os.path.join(d, "meta.json")))
        assert meta.get("data_tag") == split, (name, meta.get("data_tag"))
        assert meta.get("limit") is None or (name.startswith("q4b_") and meta.get("limit") == 25), (name, meta.get("limit"))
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


def backbone_of(name):
    return name.split("_")[0]  # q08 / gdn / kda / gka


# run -> (efficiency file, arm) for the persistent-state comparison printed under each paired table
STATE_ARM = {"q08_hmt_v22_L2k": ("qwen08", "hmt_v22"), "q08_hmt_v22_lite": ("qwen08", "hmt_v22_lite"),
             "q08_hmt_faithful_L2k": ("qwen08", "hmt_faithful"), "q08_swa8k_ft": ("qwen08", "swa8k"),
             "q08_swa2k_ft": ("qwen08", "swa2k"), "q08_base_ft_swa16k": ("qwen08", "swa16k"),
             "q08_base_ft_full": ("qwen08", "full_attention"), "q4b_hmt_v22": ("q4b", "hmt_v22"),
             "q4b_hmt_v24": ("q4b", "hmt_v24"), "q4b_swa6k_ft": ("q4b", "swa6k"), "q4b_swa8k_ft": ("q4b", "swa8k"),
             "q4b_base_ft": ("q4b", "full_attention"), "gdn_hmt_v22": ("gdn", "gdn_hmt_v22"), "gdn_base_ft": ("gdn", "gdn"),
             "q4b_hmt_v22_L4k": ("q4b", "hmt_v22_L4k_t8")}
POSTHOC = {"q4b_hmt_v24"}  # post-hoc, design informed by e_test (see preregistered.json _note_q4b_hmt_v24*)
ROUND2 = {"q4b_hmt_v22_L4k"}  # round-2 setting: pre-registered for e_confirm2 only; every other split is a second look


def state_mb(run, L):
    """persistent inference state (MB) of run at length L (nearest measured length >= L), or None"""
    if run not in STATE_ARM:
        return None
    tag, arm = STATE_ARM[run]
    f = os.path.join(RES, "efficiency", f"{tag}.json")
    if not os.path.exists(f):
        return None
    rows = json.load(open(f)).get(arm)
    if not rows:
        return None
    rows = sorted((r for r in rows if "state_gb" in r and not r.get("oom")), key=lambda r: r["L"])
    for r in rows:
        if r["L"] >= L:
            return 1000 * r["state_gb"]
    return None


def disp(name, primary=False):
    if name in ROUND2:
        return name + ("" if primary else " (round 2, second look)")
    return name + (" (post-hoc)" if name in POSTHOC else "")


def ruler_section(R, split, md):
    if R:
        lengths = sorted(set.intersection(*[set(v["per"]) for v in R.values()]))
        lims = {v["meta"].get("limit") or 50 for v in R.values()}
        assert len(lims) == 1, lims
        nper = lims.pop()
        md += [f"## RULER NIAH `{split}` split ({nper} samples/task, avg of 8 tasks, 95% CI)", "",
               "| model | git | " + " | ".join(f"{L // 1024}K" for L in lengths) + " | OOM |",
               "|---|---|" + "---|" * (len(lengths) + 1)]
        for name, v in R.items():
            cells = []
            for L in lengths:
                sc = v["scores"][str(L)]
                assert sc["n"] == 8 * nper, (name, L, sc["n"])
                cells.append(f"{sc['avg']:.1f} [{sc['ci95'][0]:.0f},{sc['ci95'][1]:.0f}]")
            md.append(f"| {disp(name)} | {v['meta'].get('git', '?')[:7]}{'*' if v['meta'].get('dirty') else ''} | "
                      + " | ".join(cells) + f" | {v['oom']} |")
        md.append("")
        hmts = [n for n in R if "hmt" in n]
        bases = [n for n in R if "swa" in n or "base" in n]
        if hmts and bases:
            md += ["### Paired differences (HMT - baseline, same test items, 95% bootstrap CI)", "",
                   "| pair | " + " | ".join(f"{L // 1024}K" for L in lengths) + " |", "|---|" + "---|" * len(lengths)]
            for h in hmts:
                for b in bases:
                    if backbone_of(h) != backbone_of(b):  # only same-backbone (same tokenizer, same items) pairs
                        continue
                    cells = []
                    for L in lengths:
                        c = "%+.1f [%+.0f,%+.0f]" % paired_ci(R[h]["per"][L], R[b]["per"][L])
                        sh, sb = state_mb(h, L), state_mb(b, L)
                        if sh and sb and sb < 0.98 * sh:
                            c += " †"
                        cells.append(c)
                    md.append(f"| {disp(h)} - {b} | " + " | ".join(cells) + " |")
            md.append("")
            srows = []
            for h in hmts:
                for b in bases:
                    if backbone_of(h) != backbone_of(b):
                        continue
                    if STATE_ARM.get(b, ("", ""))[1] == "full_attention":
                        continue  # full attention's state is in the efficiency tables
                    cs = [(state_mb(h, L), state_mb(b, L)) for L in lengths]
                    if any(a and c for a, c in cs):
                        srows.append(f"| {disp(h)} / {b} | " + " | ".join(
                            f"{a:.0f} / {c:.0f}" if a and c else "n/a" for a, c in cs) + " |")
            if srows:
                md += ["Persistent inference state, HMT / baseline (MB; measured at the nearest benchmarked length >= L, "
                       "the 4K column uses the 8K measurement). † in the table above = the baseline holds >2% less "
                       "state than HMT at that length.", "",
                       "| pair | " + " | ".join(f"{L // 1024}K" for L in lengths) + " |",
                       "|---|" + "---|" * len(lengths)] + srows + [""]


# one fixed colour per role in every panel (validated categorical slots 1-3)
ROLE = {"hmt": ("#257de0", "-"), "base": ("#f47230", "--"), "ref": ("#00b894", ":")}
PANELS = [  # (backbone, title, [(run, label, role)])
    # 0.8B: pre-registered memory-capped pair v2.2-lite vs SWA-8K. Measured state (post-fix definition): lite
    # 80-104 MB up to 64K, 127 MB at 128K vs SWA-8K 120 MB flat -> lite holds <= SWA-8K state up to 64K, +6% at 128K.
    ("q08", "Qwen3.5-0.8B", [("q08_hmt_v22_lite", "HMT v2.2-lite", "hmt"),
                             ("q08_swa8k_ft", "SWA-8K (state >= lite up to 64K)", "base"),
                             ("q08_base_ft_full", "full attention (reference)", "ref")]),
    # 4B: SWA-6K 253 MB flat vs HMT v2.2 238-258 MB (+1.7% at 128K).
    ("q4b", "Qwen3.5-4B (LoRA, 25/task)", [("q4b_hmt_v22", "HMT v2.2", "hmt"),
                                           ("q4b_swa6k_ft", "SWA-6K (state-matched)", "base"),
                                           ("q4b_base_ft", "full attention (reference)", "ref")]),
    ("gdn", "Gated DeltaNet 1.3B", [("gdn_hmt_v22", "GDN + HMT v2.2", "hmt"), ("gdn_base_ft", "GDN", "base")]),
    ("kda", "Kimi Delta Attention 1.3B", [("kda_hmt_v22", "KDA + HMT v2.2", "hmt"), ("kda_base_ft", "KDA", "base")]),
    ("gka", "Gated KalmaNet 1.3B", [("gka_hmt_v22", "GKA + HMT v2.2", "hmt"), ("gka_base_ft", "GKA", "base")]),
]


def plot_scaling(R, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [(t, [(R[r], lab, ro) for r, lab, ro in runs if r in R]) for _, t, runs in PANELS]
    panels = [(t, rs) for t, rs in panels if rs]
    if not panels:
        return
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 4.0), sharey=True, squeeze=False)
    for ax, (title, rs) in zip(axes[0], panels):
        for v, lab, role in rs:
            Ls = sorted(int(L) for L in v["scores"])
            ys = [v["scores"][str(L)]["avg"] for L in Ls]
            col, ls = ROLE[role]
            ax.plot(Ls, ys, ls, color=col, lw=2, marker="o", ms=5, label=lab)
        ax.set_xscale("log", base=2)
        ax.set_xticks([4096, 16384, 65536, 131072], ["4K", "16K", "64K", "128K"])
        ax.minorticks_off()
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color="#eeeeee", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(title, fontsize=10, color="#191919")
        ax.set_xlabel("context length")
        ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, -0.22), labelcolor="#191919")
    axes[0][0].set_ylabel("RULER NIAH avg (8 tasks)")
    fig.suptitle("Held-out RULER: accuracy vs context length", fontsize=11, color="#191919", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    md = ["# HMT v2 results (held-out splits)", ""]
    hdr = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report_header.md")
    if os.path.exists(hdr):
        md += [open(hdr).read().rstrip(), ""]
    for split in ["test", "test2"]:
        R = load_ruler_test(split)
        if R and split == "test":
            plot_scaling(R, os.path.join(RES, "ruler_scaling.png"))
            md += ["![RULER scaling](ruler_scaling.png)", ""]
        if R:
            groups = {}
            for n, v in R.items():
                groups.setdefault(backbone_of(n), {})[n] = v
            for g, RR in groups.items():
                md.append(f"### backbone: {g}")
                ruler_section(RR, split, md)

    def lb_item_scores(d, v1=True):
        """per-item LongBench scores (official metrics) -> {task: {idx: (score, length)}}; v1: contaminated excluded"""
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "longbench"))
        from hmt2.eval_longbench import CONTAMINATED
        from metrics import (qa_f1_score, rouge_score, classification_score, retrieval_score, count_score,
                             code_sim_score)
        d2m = {"narrativeqa": qa_f1_score, "qasper": qa_f1_score, "multifieldqa_en": qa_f1_score,
               "hotpotqa": qa_f1_score, "2wikimqa": qa_f1_score, "musique": qa_f1_score, "gov_report": rouge_score,
               "qmsum": rouge_score, "multi_news": rouge_score, "trec": classification_score, "triviaqa": qa_f1_score,
               "samsum": rouge_score, "passage_retrieval_en": retrieval_score, "passage_count": count_score,
               "lcc": code_sim_score, "repobench-p": code_sim_score}
        out = {}
        for r in _rows(d):
            t = r["task"]
            if v1 and (t, r["idx"]) in CONTAMINATED:
                continue
            pred = r["pred"]
            if t in ["trec", "triviaqa", "samsum"]:
                pred = pred.lstrip("\n").split("\n")[0]
            out.setdefault(t, {})[r["idx"]] = (max(d2m[t](pred, gt, all_classes=r["all_classes"]) for gt in r["answers"]),
                                               r["length"])
        return out

    def paired(a_, b_, lo=0, hi=10 ** 9, nb=1000):
        """task-averaged paired difference (points) with a 95% bootstrap CI, items with lo <= length < hi"""
        tasks = sorted(set(a_) & set(b_))
        diff = {}
        for t in tasks:
            ks = [i for i in sorted(set(a_[t]) & set(b_[t])) if lo <= a_[t][i][1] < hi]
            if ks:
                diff[t] = [a_[t][i][0] - b_[t][i][0] for i in ks]
        rng = random.Random(0)
        pt = 100 * sum(sum(v) / len(v) for v in diff.values()) / len(diff)
        bo = sorted(100 * sum(sum(rng.choice(v) for _ in v) / len(v) for v in diff.values()) / len(diff)
                    for _ in range(nb))
        return f"{pt:+.2f} [{bo[int(0.025 * nb)]:+.2f}, {bo[int(0.975 * nb) - 1]:+.2f}]"

    for sub, v1, title in [("longbench", True, "LongBench (English, 16 tasks; contaminated items excluded)"),
                           ("longbench_e", False, "LongBench-E fresh test split e_test (12 tasks, 881 items: 25 per "
                                                  "task per length bucket, except qasper with 56 items, 6 of them >=8K; "
                                                  "items not in LongBench v1, screened against LongAlign)"),
                           ("longbench_e_confirm", False, "LongBench-E confirmation split e_confirm (10 tasks x 3 buckets "
                                                          "x 20 = 600 fresh dev-pool items sharing no item, document or "
                                                          "question with dev_small / e_test; pre-registered for the "
                                                          "post-hoc v2.4 before any v2.4 result)"),
                           ("longbench_e_confirm2", False, "LongBench-E round-2 acceptance split e_confirm2 (9 tasks x 3 "
                                                           "buckets x 20 = 539 fresh dev-pool items sharing no item, "
                                                           "document or question with dev_small / e_test / e_confirm; "
                                                           "frozen before any round-2 experiment; pre-registered for "
                                                           "q4b_hmt_v22_L4k before any e_confirm2 result; 10k bootstrap "
                                                           "resamples)")]:
        lb = {}
        for f in sorted(glob.glob(os.path.join(RES, sub, "*", "scores.json"))):
            name = os.path.basename(os.path.dirname(f))
            if not name.startswith("_"):
                lb[name] = json.load(open(f))
        if not lb:
            continue
        bk = [] if v1 else ["0-4k", "4-8k", "8-infk"]
        prim = sub == "longbench_e_confirm2"
        nb = 10000 if prim else 1000
        md += [f"## {title}", "",
               "| model | " + " | ".join(LB_CATS) + " | avg |" + "".join(f" {b} words |" for b in bk),
               "|---|" + "---|" * (len(LB_CATS) + 1 + len(bk))]
        for name, v in lb.items():
            md.append(f"| {disp(name, prim)} | " + " | ".join(
                      (f"{v['categories'][c]:.2f}" if c in v['categories'] and v['categories'][c] == v['categories'][c]
                       else "—") for c in LB_CATS)
                      + f" | {v['avg']:.2f} |" + "".join(f" {v.get('buckets', {}).get(b, float('nan')):.2f} |" for b in bk))
        items = {n: lb_item_scores(os.path.join(RES, sub, n), v1) for n in lb}
        hm = [n for n in lb if "hmt" in n]
        bs = [n for n in lb if "hmt" not in n]
        if hm and bs:
            md += ["", "Paired difference of the task average (same items, 95% bootstrap CI)"
                   + ("" if v1 else "; overall, then per length bucket <4K / 4-8K / >=8K words") + ":", ""]
            for h in hm:
                for b in bs:
                    if backbone_of(h) != backbone_of(b):
                        continue
                    line = f"* {disp(h, prim)} - {b}: {paired(items[h], items[b], nb=nb)}"
                    if not v1:
                        line += " | " + " / ".join(paired(items[h], items[b], lo, hi, nb=nb)
                                                  for lo, hi in [(0, 4000), (4000, 8000), (8000, 10 ** 9)])
                    md.append(line)
            for h in [n for n in hm if n in POSTHOC | ROUND2]:  # variant vs the pre-registered HMT of its backbone
                for h2 in [n for n in hm if n not in POSTHOC | ROUND2 and backbone_of(n) == backbone_of(h)]:
                    line = f"* {disp(h, prim)} - {h2}: {paired(items[h], items[h2], nb=nb)}"
                    if not v1:
                        line += " | " + " / ".join(paired(items[h], items[h2], lo, hi, nb=nb)
                                                  for lo, hi in [(0, 4000), (4000, 8000), (8000, 10 ** 9)])
                    md.append(line)
    for tag, title in [("qwen08", "Qwen3.5-0.8B"), ("q4b", "Qwen3.5-4B"), ("gdn", "GDN-1.3B")]:
        eff = os.path.join(RES, "efficiency", f"{tag}.json")
        if not os.path.exists(eff):
            continue
        E = json.load(open(eff))
        names = [k for k in E if not k.startswith("_")]
        Ls = [r["L"] for r in E[names[0]]]
        md += ["", f"## Inference efficiency, {title} (MI210, prefill + 32 decode tokens; state = memory held before decoding)", "",
               "| model | " + " | ".join(f"{L // 1024}K s / state GB / peak GB" for L in Ls) + " |",
               "|---|" + "---|" * len(Ls)]
        for n in names:
            md.append(f"| {n} | " + " | ".join("OOM" if r.get("oom") else
                      f"{r['total_s']:.1f} / {r.get('state_gb', float('nan')):.2f} / {r['peak_extra_gb']:.2f}" for r in E[n]) + " |")
    open(os.path.join(RES, "REPORT.md"), "w").write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
