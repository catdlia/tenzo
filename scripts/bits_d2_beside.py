#!/usr/bin/env python3
"""Beside rule D2 (24.12, no verdict of its own): the pairs without Gemma, without PLLuM, by family of the base, without each pair; and the sibling effects split into what the taught language gained and what the sibling lost.

    python scripts/bits_d2_beside.py          writes results/2026-12-22_support/d2_beside.json
"""
import csv
import json

import numpy as np

import bits_analyze as A
import bits_support as B
from bits_weights import SIBLINGS

rng = np.random.default_rng(B.SEED)
CC = dict(flores=A.draws(rng), ntrex=A.draws(rng), wmt24pp=A.draws(rng))
code = {v: k for k, v in B.CARD.items()}
pairs = [(r["base"], r["adapted"], code[r["lang"]], tuple(code[t] for t in r["other_languages_also_taught"].split())) for r in csv.DictReader(open(B.OUT / "pairs.csv"))]
names = {p[i] for p in pairs for i in (0, 1)}
ms = {}
for d in [*(A.RES / "data").iterdir(), *(B.OUT / "data").iterdir()]:
    if d.name.count(".rot") == 0 and any(d.name.startswith(n + ".") for n in names):
        ms[d.name.rsplit(".", 1)[0]] = A.Model(d)
fam = {m: v.family for m, v in ms.items()}
K, N = A.SUMS.index("kl"), A.SUMS.index("n")
show = lambda q: "{point:+.3f} [{lo:+.3f}, {hi:+.3f}]".format(**q)
out = {}
for c in ("ntrex", "wmt24pp"):
    D = {n: {x: B.delta16(m, c, x, CC[c])[0] for x in B.LANGS} for n, m in ms.items() if all((c, "a", x, "", "u16") in m.S for x in ("eng", *B.LANGS))}
    P = [p for p in pairs if p[0] in D and p[1] in D]
    sets = {"all": P, "without PLLuM": [p for p in P if p[1] != "pllum-8b"], "bases that are not Gemma": [p for p in P if "Gemma" not in fam[p[0]]], "Gemma bases": [p for p in P if "Gemma" in fam[p[0]]]}
    sets.update({f"without {p[1]}": [q for q in P if q != p] for p in P})
    sets.update({f"base family {f}": [p for p in P if fam[p[0]] == f] for f in sorted({fam[p[0]] for p in P})})
    for k, s in sets.items():
        r = B.d2(D, s, fam)
        out[f"{c} | {k}"] = {i: r[i] for i in ("pairs", "languages", "did", "drop", "did_by_base_family", "verdict")}
        print(c, "|", k, "|", r["pairs"], "pairs | did", show(r["did"]), "| drop", show(r["drop"]), "| over base families", show(r["did_by_base_family"]))
    ln = lambda m, x: 0.5 * np.log2((CC[c] @ ms[m].S[c, "a", x, "", "u16"][K]) / (CC[c] @ ms[m].S[c, "a", x, "", "u16"][N]))      # KL at L=16 in bits
    for size, (a, b, x, y) in SIBLINGS.items():
        base = next(p[0] for p in pairs if p[1] == a)
        own = -((ln(a, x) - ln(base, x)) + (ln(b, y) - ln(base, y))) / 2
        lost = ((ln(b, x) - ln(base, x)) + (ln(a, y) - ln(base, y))) / 2
        eng = ((ln(a, "eng") - ln(base, "eng")) - (ln(b, "eng") - ln(base, "eng"))) / 2
        out[f"{c} | siblings {size}"] = dict(taught_language_became_cheaper=A.ci(own), the_same_language_became_dearer_in_the_sibling=A.ci(lost), sum=A.ci(own + lost), english_terms={x: float(eng[0]), y: float(-eng[0])},
                                             delta={m: {g: A.ci(D[m][g]) for g in B.LANGS} for m in (base, a, b)}, untaught_difference={g: A.ci(D[a][g] - D[b][g]) for g in B.LANGS if g not in (x, y)})
        q = out[f"{c} | siblings {size}"]
        print(c, "siblings", size, "| own KL, taught cheaper", show(q["taught_language_became_cheaper"]), "+ dearer in the sibling", show(q["the_same_language_became_dearer_in_the_sibling"]), "=", show(q["sum"]))
        if size == "7b":
            for m in (base, a, b):
                print("    ", m, {g: round(float(D[m][g][0]), 2) for g in B.LANGS})
            print("     untaught, bielik - leolm", {g: show(v) for g, v in q["untaught_difference"].items()})
(B.OUT / "d2_beside.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
