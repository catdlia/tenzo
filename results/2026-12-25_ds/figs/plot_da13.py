#!/usr/bin/env python3
"""D-A13 figure from raw cache/weights CSV: Llama-2 pair and third language on Mistral, with 95% CI."""
import importlib.util, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location("recount_da13", ROOT / "results/2026-12-25_ds/da13/recount_da13.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def main():
    res = mod.main()
    rows = []
    for corpus in ("ntrex", "wmt24pp"):
        q = res["cache"][f"{corpus} | llama2"]["per_token"]["mean"]
        rows.append((f"Llama-2 cache {corpus} (per token)", q, res["cache"][f"{corpus} | llama2"]["per_token"]["verdict"]))
    q = res["weights"]["ntrex | llama2"]["per_token"]["mean"]
    rows.append(("Llama-2 weights ntrex (per token)", q, "повторено"))
    for corpus in ("ntrex", "wmt24pp"):
        for par in ("mistral bul/pol", "mistral bul/deu"):
            sec = res["cache"][f"{corpus} | {par}"]
            rows.append((f"{par} {corpus} ({sec['unit']})", sec[sec["unit"]]["mean"], sec["verdict"]))
        sec = res["weights"][f"ntrex | {par}"]
    for par in ("mistral bul/pol", "mistral bul/deu"):
        sec = res["weights"][f"ntrex | {par}"]
        rows.append((f"{par} weights ntrex ({sec['unit']})", sec[sec["unit"]]["mean"], sec["verdict"]))
    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    for y, (lab, q, verdict) in enumerate(rows[::-1]):
        color = "#2166ac" if verdict == "повторено" else "#b2182b" if verdict == "не визначено" or verdict == "невизначено" else "#777777"
        ax.errorbar(q["point"], y, xerr=[[q["point"] - q["lo"]], [q["hi"] - q["point"]]], fmt="o", color=color, capsize=2.5, lw=1.4, ms=4.5)
        ax.text(q["hi"] + 0.04, y, f"{q['point']:.2f} [{q['lo']:.2f}, {q['hi']:.2f}] {verdict}", va="center", fontsize=6.7)
    ax.axvline(0, color="k", lw=0.8, ls=":")
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=7.2)
    ax.set_xlabel("effect (bits), 95% CI", fontsize=8)
    ax.set_title("D-A13: Llama-2 pair and third language on Mistral (raw data)", fontsize=9)
    ax.set_xlim(-0.1, 2.1); ax.grid(axis="x", alpha=0.25)
    fig.tight_layout(); fig.savefig(HERE / "fig_da13.pdf"); fig.savefig(HERE / "fig_da13.png", dpi=160)
    print("wrote", HERE / "fig_da13.png")

if __name__ == "__main__":
    main()
