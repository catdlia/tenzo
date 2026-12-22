#!/usr/bin/env python3
"""Figure: delta split into the error of the last hidden state and the KL per unit of it, before and after language adaptation (reads gain.csv and pairs.csv, NTREX, L=16).  python3 scripts/bits_plot_parts.py"""
import csv
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parents[1] / "results/2026-12-22_support"
corpus = "ntrex"
CODE = dict(DE="deu", CS="ces", PL="pol", BG="bul", UK="ukr", TR="tur", EL="ell")
NAME = dict(deu="німецька", ces="чеська", pol="польська", bul="болгарська", ukr="українська", tur="турецька", ell="грецька")
SHOW = {"tinyllama-1.1b": "TinyLlama-1.1B", "qra-1b": "Qra-1b", "gemma-3-4b-it": "Gemma-3-4B-IT", "mamaylm-4b": "MamayLM-4B", "gemma-2-2b-it": "Gemma-2-2B-IT", "bggpt-2.6b": "BgGPT-2.6B", "bggpt-4b": "BgGPT-4B",
        "llama-3.1-8b": "Llama-3.1-8B", "pllum-8b": "PLLuM-8B", "mistral-7b": "Mistral-7B", "bielik-7b": "Bielik-7B"}
P = {}
for r in csv.DictReader(open(OUT / "gain.csv")):
    if r["scheme"] == "u16":
        P.setdefault(r["model"], {}).setdefault(r["lang"], {})[r["part"]] = float(r["value"])
P = {m: {x: (v["total"], v["state_error"], v["gain"]) for x, v in d.items()} for m, d in P.items()}
pairs = []
for r in csv.DictReader(open(OUT / "pairs.csv")):
    b, a, x = r["base"], r["adapted"], CODE[r["lang"]]
    others = [g for g in CODE.values() if g != x and g not in [CODE[t] for t in r["other_languages_also_taught"].split()]]
    if all(g in P.get(m, {}) for m in (b, a) for g in [x, *others]):
        pairs.append((b, a, x, others))
assert pairs, "no complete pair"
INK, MUTED, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
REST, SENS = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 8, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
fig, ax = plt.subplots(1, len(pairs), figsize=(1.95 * len(pairs) + 0.6, 3.5), sharey=True, squeeze=False)
for i, (a, (b, ad, x, others)) in enumerate(zip(ax[0], pairs)):
    for g, langs in enumerate(([x], others)):
        for k, m in enumerate((b, ad)):
            d, s, q = np.mean([P[m][z] for z in langs], 0)
            at = g * 2.5 + k
            up = dn = 0.0
            for v, c, lab in ((q, REST, "чутливість виходу (KL на одиницю похибки стану)"), (s, SENS, "похибка прихованого стану")):
                bot = up if v >= 0 else dn
                a.bar(at, v, 0.72, bottom=bot, color=c, edgecolor="white", lw=1.2, label=lab if (g, k, i) == (0, 0, 0) else None)
                up, dn = (up + v, dn) if v >= 0 else (up, dn + v)
            a.plot([at - 0.42, at + 0.42], [d, d], color=INK, lw=2, label="разом" if (g, k, i) == (0, 0, 0) else None)
            a.text(at, up + 0.02, f"{d:+.2f}".replace("-", "−"), ha="center", va="bottom", fontsize=8)
    a.axhline(0, color=BASE, lw=1)
    a.set_xticks([0, 1, 2.5, 3.5], ["до", "після"] * 2)
    for pos, t in ((0.5, NAME[x]), (3.0, "мови, яких\nне вчили")):
        a.text(pos, -0.115, t, transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=8, color=INK)
    a.set_title(f"{SHOW.get(b, b)}\n→ {SHOW.get(ad, ad)}", fontsize=8.5, loc="left")
    a.grid(axis="y", color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.spines[["top", "right", "left", "bottom"]].set_visible(False)
    a.tick_params(length=0)
    a.margins(y=0.1)
ax[0, 0].set_ylabel("½·log₂ відношення до англійської, біти")
fig.legend(loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0.02, 1, 0.94))
for e in ("png", "pdf"):
    fig.savefig(OUT / f"fig_parts_{corpus}.{e}", dpi=200, metadata={"CreationDate": None} if e == "pdf" else None)
print("pairs:", [(b, a, x) for b, a, x, _ in pairs])
