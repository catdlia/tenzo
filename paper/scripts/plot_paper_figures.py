#!/usr/bin/env python3
"""Figures of the paper from committed CSVs only (paper/data/*.csv). Black and grey, one column wide (3.03 in).

    python3 paper/scripts/plot_paper_figures.py
"""
import csv
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA, OUT = ROOT / "paper/data", ROOT / "paper/latex/figures"
INK, GREY, GRID = "#000000", "#777777", "#dddddd"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"], "font.size": 7, "pdf.fonttype": 42,
                     "axes.linewidth": .5, "xtick.major.width": .5, "xtick.major.size": 2, "ytick.major.size": 0, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False})


def rows(name):
    return list(csv.DictReader(open(DATA / name)))


def positions(names, fams, gap=.45):
    """y positions from the top, a small gap where the family changes"""
    y, out = 0., {}
    for i, n in enumerate(names):
        if i and fams[n] != fams[names[i - 1]]:
            y -= gap
        out[n] = y
        y -= 1
    return out


def dot(ax, x, lo, hi, y, marker, solid, ms=3.6):
    ax.plot([lo, hi], [y, y], color=INK if solid else GREY, lw=.8, solid_capstyle="butt", zorder=2)
    ax.plot([x], [y], marker, ms=ms, mfc=INK if solid else "white", mec=INK, mew=.7, zorder=3)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", metadata={"Creator": None, "Producer": None, "CreationDate": None})
    fig.savefig(pathlib.Path(OUT / f"{name}.png"), dpi=200, metadata={"Software": None})


def fig_gap():
    R = rows("fig_gap.csv")
    names = list(dict.fromkeys(r["name"] for r in R)); fams = {r["name"]: r["family"] for r in R}
    y = positions(names, fams)
    fig, axes = plt.subplots(1, 2, figsize=(3.03, 4.3), sharey=True, gridspec_kw=dict(width_ratios=[1, 1.55], wspace=.06, left=.335, right=.985, top=.94, bottom=.085))
    lim = {"q8_0_q8_0": (-.5, .5), "q4_0_q4_0": (-.75, 2.05)}
    for ax, c, t in zip(axes, lim, ("q8_0 / q8_0", "q4_0 / q4_0")):
        ax.axvline(0, color=INK, lw=.6, zorder=1)
        if c == "q8_0_q8_0":
            ax.axvspan(-.2, .2, color="#ececec", lw=0, zorder=0)
        for r in (r for r in R if r["config"] == c):
            x, lo, hi, yy = float(r["R_pp"]), float(r["lo"]), float(r["hi"]), y[r["name"]]
            if hi < 0 and x < lim[c][0]:
                ax.annotate("", (lim[c][0], yy), (lim[c][0] + .17, yy), arrowprops=dict(arrowstyle="-|>", color=INK, lw=.8, mutation_scale=6), zorder=3)
                ax.text(lim[c][0] + .2, yy, f"\u2212{-x:.1f} [\u2212{-lo:.1f}, \u2212{-hi:.1f}]", ha="left", va="center", fontsize=5, bbox=dict(fc="white", ec="none", pad=.6), zorder=4)
            elif lo > lim[c][1]:
                w = lim[c][1] - lim[c][0]
                ax.annotate("", (lim[c][1], yy), (lim[c][1] - (.125 if w > 2 else .17) * w, yy), arrowprops=dict(arrowstyle="-|>", color=INK, lw=.8, mutation_scale=6), zorder=3)
                ax.text(lim[c][1] - (.15 if w > 2 else .2) * w, yy, f"+{x:.1f} [{lo:.1f}, {hi:.1f}]", ha="right", va="center", fontsize=5.8 if w > 2 else 5, bbox=dict(fc="white", ec="none", pad=.6), zorder=4)
            else:
                dot(ax, x, lo, hi, yy, "o", lo > 0 or hi < 0)
        ax.set_xlim(lim[c]); ax.set_title(t, fontsize=7, pad=3); ax.grid(axis="x", color=GRID, lw=.4); ax.set_axisbelow(True)
    axes[0].set_xticks([-.4, 0, .4]); axes[1].set_xticks([-.5, 0, .5, 1, 1.5, 2])
    axes[0].set_xticklabels(["\u22120.4", "0", "0.4"]); axes[1].set_xticklabels(["\u22120.5", "0", "0.5", "1", "1.5", "2"])
    axes[0].set_yticks([y[n] for n in names], [n + ("\u2020" if n == "Qwen2.5-7B" else "") for n in names], fontsize=6.5)
    axes[0].set_ylim(min(y.values()) - .7, .7)
    fig.text(.66, .012, "Ukrainian loss minus English loss, pp", ha="center", fontsize=7)
    save(fig, "fig_gap")


def fig_rotation():
    R = rows("fig_rotation.csv")
    names = list(dict.fromkeys(r["name"] for r in R)); fams = {r["name"]: r["family"] for r in R}
    y = positions(names, fams, .35)
    fig, ax = plt.subplots(figsize=(3.03, 3.55)); fig.subplots_adjust(left=.335, right=.985, top=.935, bottom=.1)
    ax.axvline(0, color=INK, lw=.6, zorder=1)
    for r in R:
        uk = r["lang"] == "uk"
        dot(ax, float(r["on_minus_off_pp"]), float(r["lo"]), float(r["hi"]), y[r["name"]] + (.17 if uk else -.17), "o" if uk else "s", uk, 3.4)
    ax.set_yticks([y[n] for n in names], names, fontsize=6.5); ax.set_ylim(min(y.values()) - .7, .7)
    ax.set_xticks([-2, -1.5, -1, -.5, 0, .5], ["\u22122", "\u22121.5", "\u22121", "\u22120.5", "0", "0.5"]); ax.set_xlim(-2.1, .8)
    ax.grid(axis="x", color=GRID, lw=.4); ax.set_axisbelow(True)
    ax.set_xlabel("loss with rotation minus loss without, pp", fontsize=7, labelpad=2)
    h = [plt.Line2D([], [], marker="o", ls="", ms=3.4, mfc=INK, mec=INK), plt.Line2D([], [], marker="s", ls="", ms=3.4, mfc="white", mec=INK)]
    ax.legend(h, ["Ukrainian", "English"], loc="lower center", bbox_to_anchor=(.45, .985), ncol=2, frameon=False, fontsize=6.5, handletextpad=.2, borderpad=.1)
    save(fig, "fig_rotation")


if __name__ == "__main__":
    fig_gap(); fig_rotation()
