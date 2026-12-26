#!/usr/bin/env python3
"""D-A9 figure from results/2026-12-25_ds/da9/recount_da9.json."""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = ROOT / "results/2026-12-25_ds/da9/recount_da9.json"
NAMES = {"eurollm-1.7b": "EuroLLM-1.7B", "gemma-3-4b-pt": "Gemma-3-4B-PT",
         "llama-3.2-3b": "Llama-3.2-3B", "olmo-2-1b": "OLMo-2-1B",
         "qwen3-1.7b": "Qwen3-1.7B", "smollm3-3b": "SmolLM3-3B"}


def main():
    d = json.loads(SRC.read_text(encoding="utf-8"))
    rows = sorted([(m, d["r_by_model"][m], d["spearman"][m]) for m in d["models"]], key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    for y, (m, r, rho) in enumerate(rows):
        color = "#2166ac" if r > 0 else "#b2182b"
        ax.barh(y, r, color=color, alpha=0.72, height=0.58)
        ax.plot([0, r], [y, y], color=color, lw=1.1)
        ax.plot(r, y, "o", color=color, ms=4.5)
        ax.text(r + (0.025 if r >= 0 else -0.025), y,
                f"{r:+.3f}  (rho {rho:+.2f})", va="center",
                ha="left" if r >= 0 else "right", fontsize=7.5)
    o = d["r"]
    ax.axvspan(o["lo"], o["hi"], color="#2166ac", alpha=0.10, lw=0)
    ax.axvline(o["point"], color="#2166ac", lw=1.2, ls="-", alpha=0.85)
    ax.axvline(0.5, color="#b2182b", lw=0.9, ls="--")
    ax.axvline(0, color="k", lw=0.8, ls=":")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([NAMES.get(m, m) for m, _, _ in rows], fontsize=8)
    ax.set_xlim(-0.28, 1.28)
    ax.set_xlabel("Pearson r: Q4_K_M delta vs cache L=16 delta (7 languages); 95% CI band of mean r", fontsize=8)
    ax.set_title(f"D-A9: six new families; mean r {o['point']:+.3f} [{o['lo']:+.3f}, {o['hi']:+.3f}] "
                 f"(dashed 0.5); verdict: {d['verdict']}", fontsize=8.5)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(HERE / "fig_da9.pdf")
    fig.savefig(HERE / "fig_da9.png", dpi=160)
    print("wrote", HERE / "fig_da9.png")


if __name__ == "__main__":
    main()
