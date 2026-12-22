#!/usr/bin/env python3
"""Figure: KL per token against bits, English and Ukrainian, one panel per model (reads data/*/windows.csv through bits_analyze).  python3 scripts/bits_plot.py [corpus]"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import bits_analyze as A  # noqa: E402

corpus = sys.argv[1] if len(sys.argv) > 1 else "flores"
ms = [A.Model(p.parent) for p in sorted((A.RES / "data").glob("*/windows.csv")) if ".rot" not in p.parent.name and not (p.parent.name.startswith("olmo") and "legacy" in p.parent.name)]
ms = sorted((m for m in ms if m.pool and m.has(corpus, "ukr")), key=lambda m: (m.family, m.name))
C = np.ones((1, A.NWS[corpus]))
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
STY = {"eng": ("англійська", "#257de0", "o"), "ukr": ("українська", "#f47230", "s")}
nc = min(4, len(ms)) if len(ms) != 5 else 3
nr = -(-len(ms) // nc)
plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(nr, nc, figsize=(2.35 * nc, 2.2 * nr + 0.5), sharex=True, sharey=True, squeeze=False)
for a in ax.flat[len(ms):]:
    a.set_visible(False)
for a, m in zip(ax.flat, ms):
    for lang, (name, col, mk) in STY.items():
        lv, y = m.curve("a", lang, "ukr", C, corpus)
        a.plot(np.log2(lv), y[0], color=col, marker=mk, ms=4.5, lw=1.6, mec="white", mew=0.7, label=name, clip_on=False)
    d = m.delta("a", "ukr", 16, C, corpus)[0][0]
    a.set_title(m.name, fontsize=8.5, color=INK, loc="left")
    a.text(0.97, 0.93, f"delta {d:+.2f} біта", transform=a.transAxes, ha="right", va="top", color=INK, fontsize=8)
    a.set_yscale("log")
    a.grid(color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.spines[["top", "right"]].set_visible(False)
    a.spines[["left", "bottom"]].set_color(GRID)
    a.tick_params(length=0, which="both")
    a.xaxis.set_tick_params(labelbottom=True)
fig.supxlabel("біти на елемент, log₂ L (без накладних)", fontsize=8.5, color=MUTED)
fig.supylabel("KL(fp ‖ q) на токен, нат", fontsize=8.5, color=MUTED)
h, l = ax.flat[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper right", ncol=2, frameon=False, fontsize=8.5)
fig.tight_layout(rect=(0, 0, 1, 0.94))
for ext in ("png", "pdf"):
    fig.savefig(A.RES / f"fig_kl_bits_{corpus}.{ext}", dpi=170)
