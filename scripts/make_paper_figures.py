"""Paper figures generated from the result tables (never typed by hand) → results/fig_*.{png,pdf}.

* fig_half_width_bars   — debris F1 per setting at half width (dot plot: mean ± sd over 3 seeds + each seed), val/test,
                          from results/seeds_w0.5.csv; teacher from results/teacher_repro.csv (5 released ckpts).
* fig_perclass_heatmap  — validation F1 change vs the teacher per class, from results/perclass.csv.
* fig_teacher_reliability — teacher accuracy on labelled val pixels per confidence bin,
                          from results/teacher_reliability.csv.

Colours: categorical slots 1–2 (#2a78d6, #eb6834), diverging red ↔ grey ↔ blue; validated with the dataviz
validator (light surface).
"""
from __future__ import annotations

import csv
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "savefig.dpi": 300, "pdf.fonttype": 42})


def rows(name):
    with open(RES / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(RES / f"{stem}.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("wrote", RES / f"{stem}.png")


def half_width_bars():
    seeds = defaultdict(list)                                    # (method, split) -> [debris F1 per seed]
    for r in rows("seeds_w0.5.csv"):
        seeds[(r["method"], r["split"])].append(float(r["debris_f1"]))
    for r in rows("teacher_repro.csv"):
        if r["mode"] == "single" and r["class"] == "Marine Debris":
            seeds[("Teacher", r["split"])].append(float(r["f1"]))
    groups = [("B-long", "Labels\nonly"), ("C-long", "Debris\n×2"), ("D2", "KD\nlabelled"),
              ("E2", "KD\nunlabelled"), ("F2", "Full\nmethod"), ("Teacher", "Teacher\n(5 ckpts)")]
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    w = 0.36
    for k, (split, col) in enumerate((("val", BLUE), ("test", ORANGE))):
        for i, (m, _) in enumerate(groups):
            v = seeds[(m, split)]
            x = i + (k - 0.5) * (w + 0.04) + (0.35 if m == "Teacher" else 0)
            mu, sd = st.mean(v), st.stdev(v)
            # dot plot, not bars: the axis does not start at 0, so lengths must not carry the value
            ax.errorbar(x, mu, sd, color=col, lw=1.1, capsize=2.2, zorder=3)
            ax.scatter([x], [mu], s=34, marker="D", color=col, edgecolor="white", linewidth=0.6, zorder=5,
                       label=("validation" if split == "val" else "test") if i == 0 else None)
            ax.scatter([x + 0.11] * len(v), v, s=7, color="white", edgecolor=col, linewidth=0.7, zorder=4)
            ax.text(x, max(mu + sd, max(v)) + 1.2, f"{mu:.1f}", ha="center", va="bottom", fontsize=6, color=INK)
    ax.set_xticks([i + (0.35 if m == "Teacher" else 0) for i, (m, _) in enumerate(groups)])
    ax.set_xticklabels([g for _, g in groups], fontsize=7)
    ax.set_ylabel("Marine debris F1 (%)")
    ax.set_ylim(30, 78)
    ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    ax.axvline(4.85, color=MUTED, lw=0.5, ls=":")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
    save(fig, "fig_half_width_bars")


def perclass_heatmap():
    cols = [("½ labels only", "½\nlabels"), ("½ full method", "½\nfull"), ("¼ labels only", "¼\nlabels"),
            ("¼ full method", "¼\nfull"), ("⅛ labels only (80 rounds)", "⅛ labels\n(80 ep.)")]
    delta, support = defaultdict(dict), {}
    for r in rows("perclass.csv"):
        if r["split"] == "val":
            delta[r["class"]][r["model"]] = float(r["delta_vs_teacher"])
            support[r["class"]] = int(r["support"])
    classes = sorted(support, key=lambda c: -support[c])
    data = [[delta[c][m] for m, _ in cols] for c in classes]
    cmap = LinearSegmentedColormap.from_list("rgb", ["#e34948", "#f0efec", BLUE])
    fig, ax = plt.subplots(figsize=(3.5, 3.9))
    im = ax.imshow(data, cmap=cmap, vmin=-90, vmax=90, aspect="auto")
    for i, row in enumerate(data):
        for j, v in enumerate(row):
            ax.text(j, i, "0" if round(v) == 0 else f"{round(v):+d}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > 55 else INK,
                    fontweight="bold" if classes[i] == "Marine Debris" else "normal")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([l for _, l in cols], fontsize=7)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels([f"{c} ({support[c]:,})" for c in classes], fontsize=6.5)
    for t in ax.get_yticklabels():
        if t.get_text().startswith("Marine Debris"):
            t.set_fontweight("bold")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("F1 change vs. teacher (points)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_visible(False)
    save(fig, "fig_perclass_heatmap")


def teacher_reliability():
    bins = [r for r in rows("teacher_reliability.csv") if r["table"] == "reliability" and r["split"] == "val"]
    lo = [float(b["key"][1:5]) for b in bins]
    labels = ["<0.5"] + [f"{a:.2f}".rstrip("0") + "–" + f"{b:.2f}".rstrip("0") for a, b in zip(lo[1:-1], lo[2:])] \
        + [f"≥{lo[-1]:.2f}"]
    acc = [float(b["accuracy_pct"]) for b in bins]
    share = [float(b["share_pct"]) for b in bins]
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    colors = [BLUE if l >= 0.8 else "#b9c9df" for l in lo]
    ax.bar(range(len(bins)), acc, 0.7, color=colors, zorder=2)
    for i, a in enumerate(acc):
        ax.text(i, a + 1.5, f"{a:.1f}", ha="center", va="bottom", fontsize=6.3, color=INK)
    ax.axvline(3.5, color=INK, lw=0.7, ls="--")
    ax.text(3.6, 104, "τ = 0.8", fontsize=7, color=INK, va="bottom")
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([f"{l}\n{s:.0f}% px" for l, s in zip(labels, share)], fontsize=6)
    ax.set_xlabel("Teacher confidence (max softmax) and share of labelled pixels")
    ax.set_ylabel("Teacher accuracy (%)")
    ax.set_ylim(0, 112)
    ax.yaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    save(fig, "fig_teacher_reliability")


if __name__ == "__main__":
    half_width_bars()
    perclass_heatmap()
    teacher_reliability()
