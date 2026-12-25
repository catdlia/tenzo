#!/usr/bin/env python3
"""D-A12 figure from raw GGUF Q4_K_M CSV (commit 6b384dbf): sibling effect in three pairs with 95% CI."""
import importlib.util, pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location("recount_da12", ROOT / "results/2026-12-25_ds/da12/recount_da12.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def main():
    res = mod.main()
    order = [("4b", "Gemma-3-4B (UK/BG)"), ("9b", "Gemma-2-9B (UK/BG)"), ("7b", "Mistral-7B (PL/DE)")]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for y, (pid, lab) in enumerate(order[::-1]):
        r = res["pairs"][pid]
        q = r["mean"]; c = r["first"]; c2 = r["second"]
        ax.errorbar(q["point"], y, xerr=[[q["point"] - q["lo"]], [q["hi"] - q["point"]]], fmt="o", color="#2166ac", capsize=3, lw=1.6)
        ax.text(q["hi"] + 0.04, y, f"{q['point']:.3f} [{q['lo']:.3f}, {q['hi']:.3f}]", va="center", fontsize=7.5)
        ax.plot([c["point"], c2["point"]], [y - 0.12, y - 0.12], "|", color="#555555", ms=8)
    ax.axvline(0, color="k", lw=0.8, ls=":")
    ax.axvline(0.12, color="#b2182b", lw=0.8, ls="--")
    ax.set_yticks(range(len(order))); ax.set_yticklabels([lab for _, lab in order[::-1]], fontsize=8)
    ax.set_xlabel("GGUF Q4_K_M sibling effect (bits), 95% CI; ticks = two taught languages", fontsize=8)
    ax.set_title("D-A12: sibling effect in real llama.cpp Q4_K_M weights (raw data 6b384dbf)", fontsize=9)
    ax.set_xlim(-0.05, 1.75); ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(HERE / "fig_da12.pdf"); fig.savefig(HERE / "fig_da12.png", dpi=160)
    print("wrote", HERE / "fig_da12.png")

if __name__ == "__main__":
    main()
