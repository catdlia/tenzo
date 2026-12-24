#!/usr/bin/env python3
"""Loss on the REAL text for the siblings, compressed cache: rise of the NLL per token. Effect = how much less the taught language loses than in the sibling, mean of the two; placebo = largest such half difference among languages neither was taught.
Description, after the data. The scripts of core and critic were not opened."""
import csv, io, itertools, numpy as np
from recount_bits import git
from sibling_table import CODE, PAIRS, ix
q = lambda v: f"{v[0]:+.4f} [{np.percentile(v[1:], 2.5):+.4f}, {np.percentile(v[1:], 97.5):+.4f}]"; worse = {16: 0, 8: 0}; low = {16: 0, 8: 0}
for base, a, la, b, lb, src, _ in PAIRS:
    D = {}
    for m in (a, b):
        for r in csv.DictReader(io.StringIO(git("show", f"{src[0]}:{src[1]}/{m}.legacy32/windows.csv"))):
            if r["variant"] == "a" and not r["partner"] and r["scheme"] in ("u16", "u8"): D.setdefault((m, r["corpus"], r["lang"], int(r["scheme"][1:])), np.full((32, 2), np.nan))[int(r["window"])] = float(r["n"]), float(r["nq"]) - float(r["nfp"])
    for L in (16, 8):
        for c in ("ntrex", "wmt24pp"):
            f = lambda m, l: D[m, c, l, L][ix, 1].sum(1) / D[m, c, l, L][ix, 0].sum(1); d = {l: f(b, l) - f(a, l) for l in CODE if l != "eng"}; e = (d[la] - d[lb]) / 2
            p = max((abs(d[x][0] - d[y][0]) / 2, CODE[x], CODE[y]) for x, y in itertools.combinations([l for l in d if l not in (la, lb)], 2)); worse[L] += p[0] > e[0]; low[L] += np.percentile(e[1:], 2.5) > 0
            print(f"{base} {L} levels {c}: {CODE[la]} {q(d[la])} {CODE[lb]} {q(-d[lb])} mean {q(e)} | placebo {p[0]:.4f} {p[1]}-{p[2]}{' LARGER than the effect' if p[0] > e[0] else ''}")
print("of 6 cells: lower limit above zero", low, "; placebo larger than the effect", worse)
