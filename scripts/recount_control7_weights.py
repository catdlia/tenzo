#!/usr/bin/env python3
"""Control of the third pair under weights by languages neither model was taught (rules 22604d64 and b450b596 of the bits branch, before the data). The script of core was not opened. Usage: recount_control7_weights.py"""
import itertools, numpy as np
from sibling_table import CODE, G, ix, sur, weights
from recount_who_pays import raw
D = (G, "results/2026-12-23_big/wq_7b"); a, b = weights(D, "bielik-7b"), weights(D, "leolm-7b"); q = lambda v: f"{v[0]:+.3f} [{np.nanpercentile(v[1:], 2.5):+.3f}, {np.nanpercentile(v[1:], 97.5):+.3f}]"
for name, f in (("anchored to English", sur), ("without English, half log2 KL", raw)):
    x, y = f(a), f(b); d = {l: y[l] - x[l] for l in x if l != "eng"}; U = [l for l in d if l not in ("pol", "deu")]; e = (d["pol"] - d["deu"]) / 2; P = np.array([abs(d[s] - d[t]) / 2 for s, t in itertools.combinations(U, 2)])
    print(f"== {name}; not taught:", " ".join(f"{CODE[l]} {q(d[l])}" for l in U)); print(f"  effect {q(e)} | largest of {len(P)} contrasts {q(P.max(0))} | effect minus it {q(e - P.max(0))}")
    for t, w in [("mean of three", U)] + [("without " + CODE[u], [l for l in U if l != u]) for u in U] + [("only " + CODE[u], [u]) for u in U]:
        s = np.mean([d[l] for l in w], 0); print(f"  shift {t:14s} {q(s)} | DE beyond it {q(s - d['deu'])} | PL beyond it {q(d['pol'] - s)}")
    print(f"  spread of the untaught, SD {np.std([d[l][0] for l in U], ddof=1):.2f}")
