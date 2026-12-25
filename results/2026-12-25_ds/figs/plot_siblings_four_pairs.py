#!/usr/bin/env python3
"""Figure (a): sibling effect for four pairs and two corpora (NTREX, WMT24++), 95% intervals, cache simulator."""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sibling_data as SD  # noqa: E402

ORDER = ["4b", "9b", "7b", "llama2"]
LABELS = {"4b": "Gemma-3-4B\nUK/BG", "9b": "Gemma-2-9B\nUK/BG", "7b": "Mistral-7B\nPL/DE", "llama2": "Llama-2-7B\nPL/DE"}
SHORT = {"4b": "Gemma-3-4B", "9b": "Gemma-2-9B", "7b": "Mistral-7B", "llama2": "Llama-2-7B"}


def main():
    rows = SD.collect()
    SD.rows_to_csv(rows, HERE / "siblings_four_pairs.csv")
    by = {(r["pair"], r["corpus"]): r for r in rows if r["stage"] == "cache"}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), sharex=True)
    for ax, corpus, title in ((axes[0], "ntrex", "NTREX"), (axes[1], "wmt24pp", "WMT24++")):
        ys = list(range(len(ORDER)))[::-1]
        for y, p in zip(ys, ORDER):
            r = by[p, corpus]
            q = r["mean"]
            color = "#2166ac" if r["verdict"] == "повторено" else "#b2182b" if r["verdict"] == "не повторено" else "#777777"
            ax.errorbar(q["point"], y, xerr=[[q["point"] - q["lo"]], [q["hi"] - q["point"]]],
                        fmt="o", color=color, capsize=3, lw=1.5, ms=5)
            ax.text(q["hi"] + 0.03, y, f"{q['point']:.2f} [{q['lo']:.2f}, {q['hi']:.2f}]",
                    va="center", fontsize=7.5)
            if p == "llama2" and corpus == "ntrex":
                ax.text(0.02, 0.02, "Llama-2 NTREX: PL lower bound < 0\nmean shown; verdict undetermined",
                        transform=ax.transAxes, fontsize=6.3, color="#b2182b", va="bottom",
                        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
        ax.axvline(0, color="k", lw=0.8, ls=":")
        ax.set_yticks(ys)
        ax.set_yticklabels([LABELS[p] for p in ORDER], fontsize=8)
        ax.set_xlabel("bits cheaper (mean of two taught languages), 95% CI", fontsize=8)
        ax.set_title(f"{title} — cache, 16 levels (4 bits)", fontsize=9)
        ax.set_xlim(-0.15, 2.1)
        ax.set_ylim(-0.35, 3.45)
        ax.grid(axis="x", alpha=0.25)
        ax.tick_params(labelsize=8)
    fig.suptitle("Sibling effect: taught language cheaper than the same language in the sibling", fontsize=10)
    fig.tight_layout()
    fig.savefig(HERE / "fig_siblings_four_pairs.pdf")
    fig.savefig(HERE / "fig_siblings_four_pairs.png", dpi=160)
    print("wrote", HERE / "fig_siblings_four_pairs.png")


if __name__ == "__main__":
    main()
