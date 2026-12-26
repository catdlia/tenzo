#!/usr/bin/env python3
"""D-A18 figure from results/2026-12-25_ds/da18_da19/recount_da18.json."""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SRC = ROOT / "results/2026-12-25_ds/da18_da19/recount_da18.json"
ORDER = ["pretrained|mamaylm-9b|ukr", "pretrained|bggpt-9b|bul",
         "instruct|mamaylm-9b|ukr", "instruct|bggpt-9b|bul"]
LABELS = {"pretrained|mamaylm-9b|ukr": "pretrained / MamayLM UK",
          "pretrained|bggpt-9b|bul": "pretrained / BgGPT BG",
          "instruct|mamaylm-9b|ukr": "instruct / MamayLM UK",
          "instruct|bggpt-9b|bul": "instruct / BgGPT BG"}
VERDICT = {"подешевшала": "cheaper", "не встановлено": "not established"}


def main():
    d = json.loads(SRC.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), sharex=True)
    for ax, corpus in zip(axes, ("ntrex", "wmt24pp")):
        cells = d["corpora"][corpus]["cells"]
        for y, key in enumerate(ORDER[::-1]):
            c = cells[key]
            color = "#2166ac" if c["verdict"] == "подешевшала" else "#777777"
            q = c["no_anchor"]
            ax.errorbar(q["point"], y + 0.11,
                        xerr=[[q["point"] - q["lo"]], [q["hi"] - q["point"]]],
                        fmt="o", color=color, capsize=3, lw=1.5, ms=4.5)
            ax.text(q["hi"] + 0.018, y + 0.11,
                    f"{q['point']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}]  {VERDICT.get(c['verdict'], c['verdict'])}",
                    va="center", fontsize=6.8)
            w = c["with_anchor"]
            ax.errorbar(w["point"], y - 0.15,
                        xerr=[[w["point"] - w["lo"]], [w["hi"] - w["point"]]],
                        fmt="D", mfc="none", mec="#555555", ecolor="#555555",
                        capsize=2.5, lw=1.1, ms=3.8)
        ax.axvline(0, color="k", lw=0.8, ls=":")
        ax.set_yticks(range(len(ORDER)))
        ax.set_yticklabels([LABELS[k] for k in ORDER[::-1]], fontsize=8)
        ax.set_title(f"{corpus} (A100)", fontsize=9)
        ax.set_xlabel("bits (taught language vs base), 95% CI; filled = no anchor, open = with anchor", fontsize=7.5)
        ax.set_xlim(-0.06, 0.56)
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle("D-A18: Gemma-2-9B controlled training (100M tokens); summary: MamayLM cheaper vs pretrained, both vs instruct", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "fig_da18.pdf")
    fig.savefig(HERE / "fig_da18.png", dpi=160)
    print("wrote", HERE / "fig_da18.png")


if __name__ == "__main__":
    main()
