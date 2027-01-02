"""Progress figures (static PNG): RULER scaling, LongBench paired differences, 4B state, 4B training throughput."""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hmt2.report import load_ruler_test

OUT = "/home/oswaldhe/hmt_work/results/figs"
BLUE, ORANGE, AQUA, GRAY, TXT, TXT2, GRID = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#191919", "#666666", "#ececec"
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": "#cccccc", "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.titlecolor": TXT, "text.color": TXT, "font.family": "DejaVu Sans"})


def clean(ax, ygrid=True):
    ax.spines[["top", "right"]].set_visible(False)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- 1. RULER scaling (held-out test split, seed 7)
R = load_ruler_test("test")
panels = [("Qwen3.5-0.8B", [("q08_hmt_v22_lite", "HMT v2.2-lite", BLUE, "-"), ("q08_swa8k_ft", "SWA-8K", ORANGE, "-"),
                            ("q08_base_ft_full", "full attention", GRAY, "--")]),
          ("Qwen3.5-4B", [("q4b_hmt_v22", "HMT v2.2", BLUE, "-"), ("q4b_swa6k_ft", "SWA-6K (matched)", ORANGE, "-"),
                          ("q4b_swa8k_ft", "SWA-8K", AQUA, "-"), ("q4b_base_ft", "full attention", GRAY, "--")]),
          ("Gated DeltaNet 1.3B", [("gdn_hmt_v22", "GDN + HMT", BLUE, "-"), ("gdn_base_ft", "GDN", ORANGE, "-")]),
          ("Kimi Delta Attention 1.3B", [("kda_hmt_v22", "KDA + HMT", BLUE, "-"), ("kda_base_ft", "KDA", ORANGE, "-")]),
          ("Gated KalmaNet 1.3B", [("gka_hmt_v22", "GKA + HMT", BLUE, "-"), ("gka_base_ft", "GKA", ORANGE, "-")])]
HF = {  # Hugging Face checkpoints each panel's models start from (baseline and HMT share the checkpoint)
    "Qwen3.5-0.8B": "Qwen/Qwen3.5-0.8B-Base",
    "Qwen3.5-4B": "Qwen/Qwen3.5-4B-Base",
    "Gated DeltaNet 1.3B": "m-a-p/1.3B-100B-GatedDeltaNet-pure",
    "Kimi Delta Attention 1.3B": "openeurollm/kda-sigmoid-1.3B-100B",
    "Gated KalmaNet 1.3B": "converted from GDN-1.3B (no public ckpt)",
}


def ruler_fig(panels, path, title=None, w=3.4, h=4.3):
    fig, axes = plt.subplots(1, len(panels), figsize=(w * len(panels), h), sharey=True)
    for ax, (ptitle, runs) in zip(axes, panels):
        for run, lab, col, ls in runs:
            if run not in R:
                continue
            Ls = sorted(int(L) for L in R[run]["scores"])
            ys = [R[run]["scores"][str(L)]["avg"] for L in Ls]
            ax.plot(Ls, ys, ls, color=col, lw=2, marker="o", ms=5, label=lab, mec="white", mew=1.0)
        ax.set_xscale("log", base=2)
        ticks = [4096, 8192, 16384, 32768, 65536, 131072]
        ax.set_xticks(ticks, ["4K", "8K", "16K", "32K", "64K", "128K"])
        ax.minorticks_off()
        ax.set_ylim(0, 102)
        ax.set_title(ptitle, fontsize=10, pad=17)
        ax.text(0.5, 1.012, HF.get(ptitle, ""), transform=ax.transAxes, ha="center", va="bottom", fontsize=7.8,
                color=TXT2, family="DejaVu Sans Mono")
        ax.set_xlabel("context length (tokens)")
        clean(ax)
        ax.legend(frameon=False, fontsize=8.5, loc="lower left", labelcolor=TXT)
    axes[0].set_ylabel("RULER NIAH accuracy (avg of tasks)")
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160 if title else 200, bbox_inches=None if title else "tight")
    plt.close(fig)


ruler_fig(panels, f"{OUT}/1_ruler_scaling.png",
          "RULER NIAH on the held-out test split: HMT keeps retrieval beyond the attention window "
          "(Qwen: vs memory-matched SWA; SSMs: vs the same SSM fine-tuned identically)")
# slide version: no title, without the GKA panel
ruler_fig([p_ for p_ in panels if not p_[0].startswith("Gated KalmaNet")], f"{OUT}/slide_ruler.png", w=3.6)

# ---------------------------------------------------------------- 2. LongBench: with vs without HMT
def bars(ax, groups, methods, vals, diffs=None, ymax=62):
    n = len(methods); w = 0.8 / n
    for j, (m, col, hatch) in enumerate(methods):
        for i, g in enumerate(groups):
            v = vals[m].get(g)
            x = i - 0.4 + w * (j + 0.5)
            if v is None:
                ax.text(x, 1.0, "not run", rotation=90, ha="center", va="bottom", fontsize=7, color=TXT2)
                continue
            ax.bar(x, v, w * 0.92, color=col, edgecolor="white", linewidth=0, hatch=hatch,
                   label=m if i == 0 else None)
            ax.text(x, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, color=TXT)
    if diffs:
        for i, g in enumerate(groups):
            if g in diffs:
                ax.text(i, ymax - 1.5, diffs[g], ha="center", va="top", fontsize=7.6, color=TXT2)
    ax.set_xticks(range(len(groups)), groups, fontsize=8.5)
    ax.set_ylim(0, ymax)
    clean(ax)
    ax.tick_params(axis="x", length=0)


fig, axes = plt.subplots(1, 3, figsize=(17, 4.9), gridspec_kw={"width_ratios": [1.55, 0.85, 1.15]})
M4 = [("HMT v2.2", BLUE, None), ("SWA-6K (memory-matched)", ORANGE, None), ("SWA-8K (26% more state than SWA-6K)", AQUA, None),
      ("full attention (reference)", "#b3b3b3", None)]
G4 = ["LongBench v1\n(16 tasks)", "LongBench-E\ne_test", "LongBench-E\ne_confirm", "LongBench-E\ne_confirm2"]
V4 = {"HMT v2.2": dict(zip(G4, [45.28, 50.92, 47.98, 42.84])),
      "SWA-6K (memory-matched)": dict(zip(G4, [44.51, 51.95, 48.09, 45.30])),
      "SWA-8K (26% more state than SWA-6K)": dict(zip(G4, [46.79, 55.08, 48.84, 48.40])),
      "full attention (reference)": dict(zip(G4[:2], [50.74, 56.06]))}
D4 = dict(zip(G4, ["HMT - SWA-6K\n+0.77 [-0.36, +1.87]", "HMT - SWA-6K\n-1.04 [-3.26, +1.07]",
                   "HMT - SWA-6K\n-0.10 [-2.60, +2.29]", "HMT - SWA-6K\n-2.47 [-5.43, +0.45]"]))
bars(axes[0], G4, M4, V4, D4, ymax=66)
axes[0].set_ylabel("LongBench score (task average)")
axes[0].set_title("Qwen3.5-4B: HMT ties memory-matched SWA on LongBench (no split significant)", fontsize=10, loc="left")
axes[0].legend(frameon=False, fontsize=8, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.13), labelcolor=TXT)

M8 = [("HMT v2.2", BLUE, None), ("SWA-8K (memory-matched)", ORANGE, None), ("full attention (reference)", "#b3b3b3", None)]
G8 = ["LongBench v1\n(16 tasks)", "LongBench-E\ne_test"]
V8 = {"HMT v2.2": dict(zip(G8, [29.52, 29.68])), "SWA-8K (memory-matched)": dict(zip(G8, [28.09, 29.91])),
      "full attention (reference)": dict(zip(G8, [29.11, 28.93]))}
D8 = dict(zip(G8, ["HMT - SWA-8K\n+1.44 [+0.59, +2.31]", "HMT - SWA-8K\n-0.23 [-2.01, +1.41]"]))
bars(axes[1], G8, M8, V8, D8, ymax=40)
axes[1].set_title("Qwen3.5-0.8B: HMT wins v1, ties e_test", fontsize=10, loc="left")
axes[1].legend(frameon=False, fontsize=8, ncol=1, loc="upper left", bbox_to_anchor=(0, -0.13), labelcolor=TXT)

# 4B by input length, pooled over the three LongBench-E splits (mean of split-level bucket scores)
B = {"HMT v2.2": [(55.4, 48.4, 48.32), (51.21, 46.93, 45.8), (54.42, 39.59, 34.54)],
     "SWA-6K (memory-matched)": [(56.37, 51.88, 47.29), (52.52, 48.69, 43.05), (49.9, 47.28, 38.72)],
     "SWA-8K (26% more state than SWA-6K)": [(59.33, 53.7, 51.84), (53.3, 48.2, 45.01), (52.12, 51.8, 41.3)]}
GB = ["<4K words", "4-8K words", ">=8K words"]
VB = {m: {g: sum(r[k] for r in v) / 3 for k, g in enumerate(GB)} for m, v in B.items()}
DB = dict(zip(GB, ["HMT - SWA-6K\n+0.52 [-1.54, +2.53]", "HMT - SWA-6K\n-4.15 [-6.78, -1.57]",
                   "HMT - SWA-6K\n+0.07 [-2.91, +2.97]"]))
bars(axes[2], GB, M4[:3], VB, DB, ymax=66)
axes[2].set_title("Qwen3.5-4B by input length (3 LongBench-E splits,\n2,020 items): the gap is at 4-8K words",
                  fontsize=10, loc="left")
fig.suptitle("LongBench, with vs without HMT (paired differences with 95% bootstrap CIs above each group)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(f"{OUT}/2_longbench.png", dpi=160, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 3. memory and speed vs the other methods
def load(f):
    d = json.load(open(f"/home/oswaldhe/hmt_work/results/efficiency/{f}.json")); return d.get("results", d)
E4, E8, EG = load("q4b"), load("qwen08"), load("gdn")
FULL = "#9a9a9a"
fig, axes = plt.subplots(2, 4, figsize=(21, 8.6), gridspec_kw={"width_ratios": [1, 1, 1, 1.55]})
ticks = ([8192, 16384, 32768, 65536, 131072, 262144], ["8K", "16K", "32K", "64K", "128K", "256K"])
def line(ax, D, arm, key, lab, col, ls="-", dy=0, scale=1.0):
    L = [r["L"] for r in D[arm]]; y = [r[key] * scale for r in D[arm]]
    ax.plot(L, y, ls, color=col, lw=2, marker="o", ms=5, mec="white")
    ax.annotate(lab, (L[-1], y[-1]), xytext=(6, dy), textcoords="offset points", va="center", fontsize=8.3, color=TXT)
panels = [
    (axes[0, 0], E4, "state_gb", 1000, [("full_attention", "full attention", FULL, "--", 0), ("swa6k", "SWA-6K", ORANGE, "-", 6),
                                        ("hmt_v22", "HMT v2.2", BLUE, "-", -6)],
     "Qwen3.5-4B memory: HMT ~ SWA-6K (flat),\nfull attention grows 32 KB / token", "state (MB, log)", True),
    (axes[0, 1], E8, "state_gb", 1000, [("full_attention", "full attention", FULL, "--", 0), ("swa8k", "SWA-8K", ORANGE, "-", -6),
                                        ("hmt_v22", "HMT v2.2", BLUE, "-", 6)],
     "Qwen3.5-0.8B memory: HMT grows 0.8 KB / token\n(index), full attention 12 KB / token", "state (MB, log)", True),
    (axes[0, 2], EG, "state_gb", 1000, [("gdn_hmt_v22", "GDN + HMT", BLUE, "-", 0), ("gdn", "GDN", ORANGE, "-", 0)],
     "Gated DeltaNet 1.3B memory: HMT adds\n61-124 MB to GDN's constant 52 MB", "state (MB)", False),
    (axes[1, 0], E4, "total_s", 1, [("full_attention", "full attention", FULL, "--", 0), ("hmt_v22", "HMT v2.2", BLUE, "-", 6),
                                    ("swa6k", "SWA-6K", ORANGE, "-", -6)],
     "Qwen3.5-4B speed: 128K in 24.6 s (HMT) vs\n47.3 s (full) vs 19.2 s (SWA-6K)", "prefill + 32-token decode (s)", False),
    (axes[1, 1], E8, "total_s", 1, [("full_attention", "full attention", FULL, "--", 0), ("hmt_v22", "HMT v2.2", BLUE, "-", 6),
                                    ("swa8k", "SWA-8K", ORANGE, "-", -6)],
     "Qwen3.5-0.8B speed: 256K in 15.2 s (HMT) vs\n56.5 s (full) vs 13.9 s (SWA-8K)", "prefill + 32-token decode (s)", False),
    (axes[1, 2], EG, "total_s", 1, [("gdn_hmt_v22", "GDN + HMT", BLUE, "-", 0), ("gdn", "GDN", ORANGE, "-", 0)],
     "Gated DeltaNet 1.3B speed: HMT 1.7x the\nSSM's time at 128-256K (both linear)", "prefill + 32-token decode (s)", False),
]
for ax, D, key, sc, arms, title, ylab, logy in panels:
    for arm, lab, col, ls, dy in arms:
        line(ax, D, arm, key, lab, col, ls, dy, sc)
    if logy:
        ax.set_yscale("log")
        tk = [50, 100, 200, 500, 1000, 2000, 4000]
        ax.set_yticks(tk, [f"{t:,}" for t in tk]); ax.minorticks_off()
    else:
        ax.set_ylim(bottom=0)
    ax.set_xscale("log", base=2); ax.set_xticks(*ticks); ax.minorticks_off(); ax.set_xlim(7000, 480000)
    ax.set_xlabel("context length (tokens)"); ax.set_ylabel(ylab); ax.set_title(title, fontsize=9.6, loc="left"); clean(ax)

# complexity summary (measured growth between the shortest and longest length)
ax = axes[0, 3]; ax.axis("off")
ax.set_title("Memory and compute complexity (measured)", fontsize=9.6, loc="left")
rows = [["full attention (4B)", "O(n) KV cache", "32 MB", "O(n²)"],
        ["SWA-W (4B)", "O(W), constant", "0", "O(n·W)"],
        ["HMT v2.2 (4B)", "O(L+r) KV + O(n) idx", "0.29 MB", "O(n·(L+r))"],
        ["full attention (0.8B)", "O(n) KV cache", "12.3 MB", "O(n²)"],
        ["HMT v2.2 (0.8B)", "O(L+r) KV + O(n) idx", "0.80 MB", "O(n·(L+r))"],
        ["GDN (SSM)", "O(1) recurrent", "0", "O(n)"],
        ["GDN + HMT", "O(1) + O(n) index", "0.25 MB", "O(n)"]]
tbl = ax.table(cellText=rows, colLabels=["method", "inference state", "growth/1K", "prefill"],
               colWidths=[0.31, 0.33, 0.17, 0.19], cellLoc="left", colLoc="left", bbox=[0.0, 0.30, 1.0, 0.62])
tbl.auto_set_font_size(False); tbl.set_fontsize(8.2)
for (r, c), cell in tbl.get_celld().items():
    cell.set_edgecolor("#e0e0e0" if r else "#bbbbbb"); cell.visible_edges = "B"
    cell.get_text().set_color(TXT if r else TXT2)
    if r == 0:
        cell.get_text().set_fontweight("bold")
    if rows[r - 1][0].startswith("HMT") or rows[r - 1][0] == "GDN + HMT" if r else False:
        cell.get_text().set_color(BLUE if c == 0 else TXT)
ax.text(0.0, 0.25,
        "L = segment (2K tokens), r = re-read tokens (<= 3K): both fixed, so HMT's attention\n"
        "KV is constant. Its only O(n) term is the int8 probe-key index (258 B / token at 4B,\n"
        "0.8% of full attention's per-token KV). 0.8B v2.2 keeps 2 probe heads; the memory-\n"
        "capped v2.2-lite grows 0.40 MB / 1K tokens. Growth measured 8K -> 128K / 256K.",
        fontsize=7.6, color=TXT2, transform=ax.transAxes, va="top")

# training throughput, same samples, Qwen3.5-4B LoRA, one MI210
ax = axes[1, 3]
tb = [("SWA-6K (baseline)", 2111, ORANGE), ("HMT v2.2, summary pass\nwithout autograd (opt-in)", 1610, BLUE),
      ("HMT v2.2", 1294, BLUE)]
yb = list(range(len(tb)))[::-1]
for y, (lab, v, col) in zip(yb, tb):
    ax.barh(y, v, color=col, height=0.55)
    ax.text(v + 30, y, f"{v:,} tok/s", va="center", fontsize=8.3, color=TXT)
ax.set_yticks(yb, [t[0] for t in tb], fontsize=8.3); ax.set_xlim(0, 2700)
ax.set_xlabel("training tokens / s (one MI210, same samples)")
ax.set_title("Qwen3.5-4B training speed: HMT costs 1.63x\nSWA-6K per token (1.31x with the opt-in)", fontsize=9.6,
             loc="left")
ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(axis="y", length=0)
ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True)
fig.suptitle("Memory and speed, HMT vs the other methods (persistent inference state = what decoding holds; MI210, bf16)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout()
fig.savefig(f"{OUT}/3_memory_speed.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("ok")
