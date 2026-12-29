"""Aggregate RULER / LongBench results into markdown tables and plots.

  python -m hmt2.report            # writes $HMT_WORK/results/REPORT.md and ruler_*.png
"""
from __future__ import annotations

import glob
import json
import os

WORK = os.environ.get("HMT_WORK", "/home/oswaldhe/hmt_work")
RES = os.path.join(WORK, "results")
TASKS8 = ["niah_single_1", "niah_single_2", "niah_single_3", "niah_multikey_1", "niah_multikey_2",
          "niah_multikey_3", "niah_multivalue", "niah_multiquery"]
LB_CATS = ["single-doc QA", "multi-doc QA", "summarization", "few-shot", "synthetic", "code"]


def load(kind):
    out = {}
    for f in sorted(glob.glob(os.path.join(RES, kind, "*", "scores.json"))):
        name = os.path.basename(os.path.dirname(f))
        if name.startswith("_"):
            continue
        out[name] = json.load(open(f))
    return out


def ruler_table(r):
    lengths = sorted({int(L) for v in r.values() for L in v})
    lines = ["| model | " + " | ".join(f"{L // 1024}K" for L in lengths) + " | avg |",
             "|---|" + "---|" * (len(lengths) + 1)]
    for name, v in r.items():
        vals = [v.get(str(L), {}).get("avg") for L in lengths]
        num = [x for x in vals if x is not None]
        lines.append(f"| {name} | " + " | ".join("-" if x is None else f"{x:.1f}" for x in vals)
                     + f" | {sum(num) / max(len(num), 1):.1f} |")
    return "\n".join(lines)


def ruler_task_table(r, name):
    v = r[name]
    lengths = sorted(int(L) for L in v)
    lines = [f"**{name}**", "", "| task | " + " | ".join(f"{L // 1024}K" for L in lengths) + " |",
             "|---|" + "---|" * len(lengths)]
    for t in TASKS8:
        lines.append(f"| {t} | " + " | ".join(f"{v[str(L)].get(t, float('nan')):.0f}" for L in lengths) + " |")
    return "\n".join(lines)


def lb_table(lb):
    lines = ["| model | " + " | ".join(LB_CATS) + " | avg (16 tasks) |", "|---|" + "---|" * (len(LB_CATS) + 1)]
    for name, v in lb.items():
        lines.append(f"| {name} | " + " | ".join(f"{v['categories'].get(c, float('nan')):.2f}" for c in LB_CATS)
                     + f" | {v['avg']:.2f} |")
    return "\n".join(lines)


def plot_ruler(r, path, names=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for name, v in r.items():
        if names and name not in names:
            continue
        Ls = sorted(int(L) for L in v)
        ax.plot([L // 1024 for L in Ls], [v[str(L)]["avg"] for L in Ls], marker="o", label=name)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("context length (K tokens)")
    ax.set_ylabel("RULER NIAH avg (8 tasks)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    r = load("ruler")
    lb = load("longbench")
    md = ["# HMT v2 results", ""]
    if r:
        md += ["## RULER NIAH (avg over 8 tasks)", "", ruler_table(r), ""]
        plot_ruler(r, os.path.join(RES, "ruler_all.png"))
        md += ["![ruler](ruler_all.png)", ""]
    if lb:
        md += ["## LongBench (English, 16 tasks)", "", lb_table(lb), ""]
    if r:
        md += ["## RULER per task", ""]
        for name in r:
            md += [ruler_task_table(r, name), ""]
    open(os.path.join(RES, "REPORT.md"), "w").write("\n".join(md))
    print("\n".join(md[:60]))


if __name__ == "__main__":
    main()
