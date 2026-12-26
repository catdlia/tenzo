#!/usr/bin/env python3
"""D-A21 figure template (synthetic selftest only; no real D-A21 data opened here).

Style matches fig_da12..fig_da14 (blue effect, red threshold 0.12, 95% CI error bars).

Usage:
  python3 plot_da21_template.py --selftest
      Generate synthetic PNG under /tmp/opencode/ (nothing is committed to the repo).
  python3 plot_da21_template.py --input analysis.json --out /path/fig_da21.png
      Plot an already-computed D-A21 analysis JSON; schema:
      {"nll_gate_passed": true,
       "corpora": {"<corpus>": {"effect":  {"point": .., "lo": .., "hi": ..},
                                 "placebo": {"point": .., "lo": .., "hi": ..}}}}
With no arguments prints this help and writes nothing.
"""
import argparse
import json
import pathlib
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, RED, GREY = "#2166ac", "#b2182b", "#777777"


def draw(data: dict, out_png: pathlib.Path, title: str) -> None:
    corpora = list(data["corpora"].keys())
    fig, ax = plt.subplots(figsize=(4.2 * max(1, len(corpora)), 3.2))
    width = 0.34
    for i, c in enumerate(corpora):
        sec = data["corpora"][c]
        for j, (key, color, lab) in enumerate((("effect", BLUE, "effect (FR vs DE)"),
                                               ("placebo", GREY, "largest placebo"))):
            q = sec[key]
            x = i + (j - 0.5) * width
            ax.errorbar(x, q["point"], yerr=[[q["point"] - q["lo"]], [q["hi"] - q["point"]]],
                        fmt="o", color=color, capsize=3, lw=1.6, label=lab if i == 0 else None)
            ax.text(x, q["hi"] + 0.02, f"{q['point']:.2f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks([i])
        ax.set_xticklabels([c], fontsize=8)
    ax.axvline(0, color="k", lw=0.8, ls=":")
    ax.axhline(0.12, color=RED, lw=0.8, ls="--", alpha=0.7)
    ax.set_ylabel("bits, 95% CI", fontsize=8)
    gate = "NLL gate OK" if data.get("nll_gate_passed") else "NLL gate FAILED"
    ax.set_title(f"{title} — {gate}", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="best")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)
    print("wrote", out_png)


def synthetic() -> dict:
    return {
        "nll_gate_passed": True,
        "corpora": {
            "ntrex": {"effect": {"point": 0.58, "lo": 0.50, "hi": 0.66},
                      "placebo": {"point": 0.21, "lo": 0.17, "hi": 0.25}},
            "wmt24pp": {"effect": {"point": 0.55, "lo": 0.48, "hi": 0.62},
                        "placebo": {"point": 0.19, "lo": 0.15, "hi": 0.23}},
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--input")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        d = pathlib.Path(tempfile.mkdtemp(prefix="tenzo_da21_plot_", dir="/tmp/opencode"))
        draw(synthetic(), d / "fig_da21_selftest.png",
             "D-A21 template (SYNTHETIC data): French/German")
        return
    if not (a.input and a.out):
        print(__doc__)
        print("Template ready; D-A21 real data must not be opened before they are released.")
        return
    draw(json.loads(pathlib.Path(a.input).read_text(encoding="utf-8")), pathlib.Path(a.out),
         "D-A21: French/German sibling effect")


if __name__ == "__main__":
    main()
