#!/usr/bin/env python3
"""Figure (b): cache (NTREX, 16 levels) against weights (same simulator, 16 levels), four pairs, 95% intervals."""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sibling_data as SD  # noqa: E402

ORDER = ["4b", "9b", "7b", "llama2"]
COLORS = {"4b": "#1b9e77", "9b": "#d95f02", "7b": "#7570b3", "llama2": "#e7298a"}


def main():
    rows = SD.collect()
    SD.rows_to_csv(rows, HERE / "siblings_four_pairs.csv")
    cache = {r["pair"]: r for r in rows if r["stage"] == "cache" and r["corpus"] == "ntrex"}
    weights = {r["pair"]: r for r in rows if r["stage"] == "weights" and r["corpus"] == "ntrex"}
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    lim = 0.0
    for p in ORDER:
        c, w = cache[p], weights[p]
        x, y = c["mean"]["point"], w["mean"]["point"]
        xe = [[x - c["mean"]["lo"]], [c["mean"]["hi"] - x]]
        ye = [[y - w["mean"]["lo"]], [w["mean"]["hi"] - y]]
        ax.errorbar(x, y, xerr=xe, yerr=ye, fmt="o", color=COLORS[p], capsize=3, lw=1.5, ms=6)
        ax.annotate(f"{SD_label(p)}\n({c['langA']}/{c['langB']})\ncache {x:.2f}, weights {y:.2f}",
                    (x, y), textcoords="offset points",
                    xytext={"4b": (12, -34), "9b": (12, -8), "7b": (-104, 14), "llama2": (95, -48)}[p],
                    fontsize=7.2, color=COLORS[p],
                    arrowprops=dict(arrowstyle="-", color=COLORS[p], lw=0.6))
        lim = max(lim, c["mean"]["hi"], w["mean"]["hi"])
    ax.plot([0, lim + 0.15], [0, lim + 0.15], "k--", lw=0.9, label="y = x")
    ax.axhline(0, color="gray", lw=0.7, ls=":")
    ax.axvline(0, color="gray", lw=0.7, ls=":")
    ax.set_xlabel("cache effect, NTREX (bits), 95% CI", fontsize=9)
    ax.set_ylabel("weights effect, NTREX (bits), 95% CI", fontsize=9)
    ax.set_title("Sibling effect: cache versus weights, four pairs", fontsize=10)
    ax.set_xlim(-0.05, lim + 0.75)
    ax.set_ylim(-0.05, lim + 0.35)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(HERE / "fig_cache_vs_weights.pdf")
    fig.savefig(HERE / "fig_cache_vs_weights.png", dpi=160)
    print("wrote", HERE / "fig_cache_vs_weights.png")


def SD_label(p):
    return {"4b": "Gemma-3-4B", "9b": "Gemma-2-9B", "7b": "Mistral-7B", "llama2": "Llama-2-7B"}[p]


if __name__ == "__main__":
    main()
