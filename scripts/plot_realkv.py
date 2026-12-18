#!/usr/bin/env python3
"""Figure "KV memory per token vs R" for results/2026-12-19_realkv/ (reads table_realkv.csv only; no model is run).

One panel per (corpus, model, backend, weight type, language): x = KV bytes per token of the config, y = R = rel_L - rel_EN
in percentage points with the pooled paired-bootstrap 95% CI (the rules of PLAN.md section 5/6). Colour = V type, marker =
K type, so that "protect V" and "protect K" at equal memory sit at the same x and differ only in colour and marker.
Rows with unknown KV bytes (no head geometry registered) are skipped.

    python3 scripts/plot_realkv.py [RUN_DIR]
"""
import csv
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

RUN = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results/2026-12-19_realkv")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
VCOL = {"f16": "#257de0", "q8_0": "#f47230", "q4_0": "#00b894"}  # default palette slots 1-3 (validated for <= 3 series)
KMARK = {"f16": "o", "q8_0": "s", "q4_0": "D"}
NAME = {"f16": "f16", "q8_0": "q8_0", "q4_0": "q4_0", "q5_1": "q5_1"}
SHORT = {"f16": "16", "q8_0": "8", "q4_0": "4"}  # point label "K/V" in nominal bits: f16 = 16, q8_0 = 8, q4_0 = 4
plt.rcParams.update({"font.size": 8.5, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.8})


def main() -> int:
    rows = [r for r in csv.DictReader(open(RUN / "table_realkv.csv", encoding="utf-8")) if r["kv_bytes_per_token"] not in ("", "None")]
    panels: dict[tuple, list] = {}
    for r in rows:
        if r["type_k"] not in KMARK or r["type_v"] not in VCOL:
            continue  # exploratory types (q5_1, iq4_nl) live in the table only
        panels.setdefault((r["corpus"], r["model"], r["backend"], r["wtype"], r["language"], r.get("v2_status", "")), []).append(r)
    if not panels:
        print("no rows with KV bytes per token; nothing to plot")
        return 1
    keys = sorted(panels)
    ncol = min(2, len(keys))
    nrow = -(-len(keys) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.9 * ncol + 0.6, 3.1 * nrow + 0.9), squeeze=False)
    for ax, key in zip(axes.flat, keys):
        corpus, model, backend, wtype, lang, v2 = key
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.axhline(0, color="#bdbdbd", lw=0.8)
        seen_x: dict[float, int] = {}
        for r in panels[key]:
            if r["type_k"] == "f16" and r["type_v"] == "f16":
                continue  # the baseline has R = 0 by construction
            x, y = float(r["kv_bytes_per_token"]) / 1024, float(r["R_pp"])
            lo, hi = float(r["R_pp_lo"]), float(r["R_pp_hi"])
            ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt=KMARK[r["type_k"]], color=VCOL[r["type_v"]], ms=6.5, mec="white",
                        mew=1.0, elinewidth=1.1, capsize=0, zorder=3)
            nth = seen_x.get(round(x, 3), 0)  # equal memory (e.g. 4/8 and 8/4) puts two points at one x: label the second one on the left
            seen_x[round(x, 3)] = nth + 1
            ax.annotate(f"{SHORT[r['type_k']]}/{SHORT[r['type_v']]}", (x, y), xytext=(6, 4) if nth == 0 else (-6, 4),
                        textcoords="offset points", fontsize=7.5, color=INK, ha="left" if nth == 0 else "right")
        ax.margins(x=0.15)  # room for the direct labels to the right of the last point
        ax.set_title(f"{model} · {corpus} · {lang.upper()} − EN\n{backend}, {wtype} weights · V2 {v2}", fontsize=8.5, loc="left", color=INK)
        ax.set_xlabel("KV cache, KiB per token (K+V, all layers)")
        ax.set_ylabel("R = rel. loss(L) − rel. loss(EN), pp")
    for ax in list(axes.flat)[len(keys):]:
        ax.set_visible(False)
    handles = [Line2D([], [], color=VCOL[v], marker="o", ls="", ms=6, label=f"V {NAME[v]}") for v in VCOL]
    handles += [Line2D([], [], color=INK2, marker=KMARK[k], ls="", ms=5.5, label=f"K {NAME[k]}") for k in KMARK]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.025))
    fig.text(0.5, 0.008, "point label = K/V type in nominal bits (16 = f16, 8 = q8_0, 4 = q4_0); bars: 95% CI, paired bootstrap over windows",
             ha="center", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out = RUN / "fig_realkv_kv_vs_R"
    fig.savefig(str(out) + ".png", dpi=200)
    fig.savefig(str(out) + ".pdf")
    print("wrote", str(out) + ".png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
