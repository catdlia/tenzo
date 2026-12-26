#!/usr/bin/env python3
"""D-A17 figure template (synthetic selftest only; no real D-A17 data opened here).

Style matches fig_da12..fig_da14 (blue effect, red threshold 0.12, 95% CI error bars).

Usage:
  python3 plot_da17_template.py --selftest
      Generate synthetic PNG under /tmp/opencode/ (nothing is committed to the repo).
  python3 plot_da17_template.py --input analysis.json --out /path/fig_da17.png
      Plot an already-computed D-A17 analysis JSON; schema:
      {"corpora": {"<corpus>": {"legacy32": {"point": 0.50, "lo": 0.44, "hi": 0.55},
                                "bf16":     {"point": 0.51, "lo": 0.45, "hi": 0.56}}}}
With no arguments prints this help and writes nothing.
"""
import argparse
import json
import pathlib
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, RED = "#2166ac", "#b2182b"


def draw(data: dict, out_png: pathlib.Path, title: str) -> None:
    corpora = list(data["corpora"].keys())
    fig, ax = plt.subplots(figsize=(4.2 * max(1, len(corpora)), 3.2))
    width = 0.34
    for i, c in enumerate(corpora):
        sec = data["corpora"][c]
        for j, (reg, color, lab) in enumerate((("legacy32", BLUE, "legacy32 (fp32)"),
                                               ("bf16", RED, "bf16 master weights"))):
            q = sec[reg]
            x = i + (j - 0.5) * width
            ax.errorbar(x, q["point"], yerr=[[q["point"] - q["lo"]], [q["hi"] - q["point"]]],
                        fmt="o", color=color, capsize=3, lw=1.6, label=lab if i == 0 else None)
            ax.text(x, q["hi"] + 0.015, f"{q['point']:.2f}", ha="center", va="bottom", fontsize=7)
        ax.set_xticks([i])
        ax.set_xticklabels([c], fontsize=8)
    ax.axvline(0, color="k", lw=0.8, ls=":")
    ax.axhline(0.12, color=RED, lw=0.8, ls="--", alpha=0.7)
    ax.set_ylabel("sibling effect (bits), 95% CI", fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="best")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)
    print("wrote", out_png)


def synthetic() -> dict:
    return {"corpora": {
        "ntrex": {"legacy32": {"point": 0.50, "lo": 0.44, "hi": 0.55},
                  "bf16": {"point": 0.51, "lo": 0.45, "hi": 0.56}},
        "wmt24pp": {"legacy32": {"point": 0.49, "lo": 0.43, "hi": 0.54},
                    "bf16": {"point": 0.50, "lo": 0.44, "hi": 0.55}},
    }}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--input")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        d = pathlib.Path(tempfile.mkdtemp(prefix="tenzo_da17_plot_", dir="/tmp/opencode"))
        draw(synthetic(), d / "fig_da17_selftest.png",
             "D-A17 template (SYNTHETIC data): Gemma-2-9B bf16 vs legacy32")
        return
    if not (a.input and a.out):
        print(__doc__)
        print("Template ready; D-A17 real data must not be opened before they are released.")
        return
    draw(json.loads(pathlib.Path(a.input).read_text(encoding="utf-8")), pathlib.Path(a.out),
         "D-A17: Gemma-2-9B bf16 vs legacy32")


if __name__ == "__main__":
    main()
