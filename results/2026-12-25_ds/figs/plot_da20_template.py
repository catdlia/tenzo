#!/usr/bin/env python3
"""D-A20 figure template (synthetic selftest only; no real D-A20 data opened here).

Style matches fig_da12..fig_da14 (blue mean effect, grey/red language ticks, red threshold 0.12).

Usage:
  python3 plot_da20_template.py --selftest
      Generate synthetic PNG under /tmp/opencode/ (nothing is committed to the repo).
  python3 plot_da20_template.py --input analysis.json --out /path/fig_da20.png
      Plot an already-computed D-A20 analysis JSON; schema:
      {"krikri_vocab_ok": true,
       "corpora": {"<corpus>": {"mean": {"point": .., "lo": .., "hi": ..},
                                 "pl":   {"point": .., "lo": .., "hi": ..},
                                 "el":   {"point": .., "lo": .., "hi": ..}}}}
With no arguments prints this help and writes nothing.
"""
import argparse
import json
import pathlib
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, RED, GREY = "#2166ac", "#b2182b", "#555555"


def draw(data: dict, out_png: pathlib.Path, title: str) -> None:
    corpora = list(data["corpora"].keys())
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for y, c in enumerate(corpora[::-1]):
        sec = data["corpora"][c]
        q = sec["mean"]
        ax.errorbar(q["point"], y, xerr=[[q["point"] - q["lo"]], [q["hi"] - q["point"]]],
                    fmt="o", color=BLUE, capsize=3, lw=1.6)
        ax.text(q["hi"] + 0.04, y, f"{q['point']:.2f} [{q['lo']:.2f}, {q['hi']:.2f}]",
                va="center", fontsize=7.5)
        ax.plot([sec["pl"]["point"], sec["el"]["point"]], [y - 0.14, y - 0.14], "|",
                color=GREY, ms=9)
        ax.plot(sec["pl"]["point"], y - 0.14, marker=">", color=GREY, ms=3)
        ax.plot(sec["el"]["point"], y - 0.14, marker="<", color=GREY, ms=3)
    ax.axvline(0, color="k", lw=0.8, ls=":")
    ax.axvline(0.12, color=RED, lw=0.8, ls="--")
    ax.set_yticks(range(len(corpora)))
    ax.set_yticklabels(corpora[::-1], fontsize=8)
    gate = "vocab gate OK" if data.get("krikri_vocab_ok") else "vocab gate FAILED (pol w29 removed)"
    ax.set_xlabel("PLLuM/Krikri sibling effect (bits), 95% CI; ticks = PL (>) / EL (<)", fontsize=8)
    ax.set_title(f"{title} — {gate}", fontsize=9)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)
    print("wrote", out_png)


def synthetic() -> dict:
    return {
        "krikri_vocab_ok": True,
        "corpora": {
            "ntrex": {"mean": {"point": 0.74, "lo": 0.64, "hi": 0.84},
                      "pl": {"point": 0.81, "lo": 0.68, "hi": 0.94},
                      "el": {"point": 0.67, "lo": 0.54, "hi": 0.80}},
            "wmt24pp": {"mean": {"point": 0.71, "lo": 0.61, "hi": 0.81},
                        "pl": {"point": 0.78, "lo": 0.65, "hi": 0.91},
                        "el": {"point": 0.64, "lo": 0.51, "hi": 0.77}},
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--input")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        d = pathlib.Path(tempfile.mkdtemp(prefix="tenzo_da20_plot_", dir="/tmp/opencode"))
        draw(synthetic(), d / "fig_da20_selftest.png",
             "D-A20 template (SYNTHETIC data): Llama-3.1-8B PLLuM/Krikri")
        return
    if not (a.input and a.out):
        print(__doc__)
        print("Template ready; D-A20 real data must not be opened before they are released.")
        return
    draw(json.loads(pathlib.Path(a.input).read_text(encoding="utf-8")), pathlib.Path(a.out),
         "D-A20: Llama-3.1-8B PLLuM/Krikri")


if __name__ == "__main__":
    main()
