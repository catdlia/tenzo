#!/usr/bin/env python3
"""D-A16 first-base figure from results/2026-12-25_ds/da16/recount_first_base.json."""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = ROOT / "results/2026-12-25_ds/da16/recount_first_base.json"


def main():
    res = json.loads(SRC.read_text(encoding="utf-8"))
    corpora = [("ntrex", "NTREX (cache, u16 target)"),
               ("wmt24pp", "WMT24++ (cache, u16 target)"),
               ("ntrexwq", "NTREX weights (wq, w16 target)")]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.2), sharex=True)
    rows = [("E", "E"), ("E_ukr", "E_ukr"), ("E_bul", "E_bul"), ("E_minus_maxN", "E - max|N|")]
    for ax, (c, title) in zip(axes, corpora):
        sec = res["corpora"][c]
        for y, (key, lab) in enumerate(rows[::-1]):
            q = sec[key]
            color = "#2166ac" if key != "E_minus_maxN" else "#b2182b"
            ax.errorbar(q["point"], y, xerr=[[q["point"] - q["lo"]], [q["hi"] - q["point"]]],
                        fmt="o", color=color, capsize=3, lw=1.5)
            ax.text(q["hi"] + 0.02, y, f"{q['point']:.3f} [{q['lo']:.3f}, {q['hi']:.3f}]",
                    va="center", fontsize=6.8)
        ax.axvline(0, color="k", lw=0.8, ls=":")
        ax.axvline(0.12, color="#b2182b", lw=0.8, ls="--")
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([lab for _, lab in rows[::-1]], fontsize=8)
        ax.set_title(f"{title}\n{sec['verdict']}; max|N|={sec['max_abs_N']:.3f}", fontsize=8)
        ax.set_xlabel("bits, 95% CI", fontsize=8)
        ax.set_xlim(-0.05, 0.72)
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("D-A16 first base (Llama-3.2-1B, 100M tokens): controlled adaptation, raw data 4c92d71e", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(HERE / "fig_da16_base1.pdf")
    fig.savefig(HERE / "fig_da16_base1.png", dpi=160)
    print("wrote", HERE / "fig_da16_base1.png")


if __name__ == "__main__":
    main()
