#!/usr/bin/env python3
"""Figure for M3 (descriptive; PLAN section 6): R = rel_UK - rel_EN (pp, with its paired-bootstrap 95% CI) against rel_EN (pp) for every row of
results/2026-12-19_ggmlbridge/table_bridge.csv. Reads the CSV only; no model is run. Colour and marker = the source of the row (T53 llama.cpp / tenzo.kv simulator
/ survey branch), so no row of one model is hidden inside another. The x axis is symmetric-log (rel_EN spans -0.4 ... +250 pp). Nothing here says that damage causes
inequality: rows of one model are not independent and the damage varies by design.

    python3 scripts/ggmlbridge_fig.py [DIR]      (default results/2026-12-19_ggmlbridge)
"""
import csv
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

RUN = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results/2026-12-19_ggmlbridge")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
GROUPS = {"engine": ("#257de0", "o", "llama.cpp, T53, engine rotation on (V2 passed)"), "simulator": ("#f47230", "s", "tenzo.kv simulator (ggml schemes)"),
          "survey": ("#00b894", "D", "llama.cpp, survey branch, rotation on (V2-lite)"), "engine_norot": ("#7a4fc4", "^", "llama.cpp, rotation off (LLAMA_ATTN_ROT_DISABLE=1, this bridge)")}
plt.rcParams.update({"font.size": 8.5, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8})


def main() -> int:
    rows = [r for r in csv.DictReader(open(RUN / "table_bridge.csv", encoding="utf-8")) if r["rel_en_pp"] not in ("", "None")]
    rows = [r for r in rows if not r["config"].endswith("fp") and "f16/f16" not in r["config"]]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.set_xscale("symlog", linthresh=1.0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.axhline(0, color="#bdbdbd", lw=0.8)
    for r in rows:
        col, mk, _ = GROUPS[r["role"]]
        x, y, lo, hi = float(r["rel_en_pp"]), float(r["R_pp"]), float(r["R_lo"]), float(r["R_hi"])
        ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt=mk, color=col, ms=5.5, mec="white", mew=0.8, elinewidth=0.9, capsize=0, zorder=3, alpha=0.95)
    ax.set_xlabel("rel_EN = NLL increase on EN vs the same engine's f16/f16, pp (symlog)")
    ax.set_ylabel("R = rel_UK − rel_EN, pp")
    ax.set_title("R against rel_EN, every row (descriptive; rows of one model are not independent)", fontsize=8.5, loc="left", color=INK)
    handles = [Line2D([], [], color=c, marker=m, ls="", ms=6, label=l) for c, m, l in GROUPS.values()]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=7.5)
    fig.text(0.5, 0.005, "bars: 95% CI of R, paired bootstrap over 32 windows; the base of each row is its own engine's f16/f16 (or ggml:f16:f16)", ha="center", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = RUN / "fig_bridge_R_vs_rel_en"
    fig.savefig(str(out) + ".png", dpi=200)
    fig.savefig(str(out) + ".pdf")
    print("wrote", str(out) + ".png", len(rows), "rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
