#!/usr/bin/env python3
"""D-A14 figure from raw cache CSV: M1 (Bielik/LeoLM), M2 (Bielik/Occiglot), M0=M2-M1 with 95% CI."""
import importlib.util, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
spec = importlib.util.spec_from_file_location("recount_da14", ROOT / "results/2026-12-25_ds/da14/recount.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

def main():
    res = mod.compute()
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), sharex=True)
    for ax, corpus in ((axes[0], "ntrex"), (axes[1], "wmt24pp")):
        sec = res[corpus]
        rows = [("M1 Bielik/LeoLM", sec["M1"]["mean_boot"], "повторено"),
                ("M2 Bielik/Occiglot", sec["M2"]["mean_boot"], sec["M2"].get("verdict", "")),
                ("M0 M2-M1", sec["M0"]["bootstrap"], sec["M0"].get("grade", ""))]
        for y, (lab, q, verdict) in enumerate(rows[::-1]):
            color = "#2166ac" if verdict == "повторено" else "#777777"
            ax.errorbar(q["point"], y, xerr=[[q["point"] - q["lo"]], [q["hi"] - q["point"]]], fmt="o", color=color, capsize=3, lw=1.5)
            ax.text(q["hi"] + 0.04, y, f"{q['point']:.3f} [{q['lo']:.3f}, {q['hi']:.3f}]", va="center", fontsize=7.5)
        ax.axvline(0, color="k", lw=0.8, ls=":")
        ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8)
        ax.set_title(f"{corpus} — raw data", fontsize=9); ax.set_xlabel("bits, 95% CI", fontsize=8)
        ax.set_xlim(-0.35, 1.45); ax.grid(axis="x", alpha=0.25)
    fig.suptitle("D-A14: second German adaptation; effect size almost unchanged (raw data 0c5605f6/559c2a5f)", fontsize=9.5)
    fig.tight_layout(); fig.savefig(HERE / "fig_da14.pdf"); fig.savefig(HERE / "fig_da14.png", dpi=160)
    print("wrote", HERE / "fig_da14.png")

if __name__ == "__main__":
    main()
