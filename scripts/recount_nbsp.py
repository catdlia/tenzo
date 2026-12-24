#!/usr/bin/env python3
"""Same-text surcharge on NTREX beside WMT24++ for the pool models that have both corpora. Reason: no-break spaces in the Polish and Czech NTREX windows (support PLAN.md, 0772e7e9).
Description, after the data. Bits above 4 at which the language has the total KL that English has at 16 levels; equal weight per family; 95 % over windows, and over families and windows.
    python3 scripts/recount_nbsp.py [ref]"""
import csv, sys, numpy as np
import recount_support as S, recount_d6 as R
from recount_bits import git, crossing, ROOT
ref = sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-22-bits"; M = S.load(ref); B = R.nll(ref); C = ("ntrex", "wmt24pp"); LV = (8, 11, 16, 23, 32, 64); G = {"EN": "eng", **S.LANGS}
fig = {(r["name"], r["lang"]): float(r["total"]) for r in csv.DictReader(open(ROOT / "paper/data/fig_surcharge.csv")) if r["kind"] == "model"}
ms = [m for m in sorted({k[0] for k in fig}) if all((c, l, 16) in M[m]["T"] and (m, c, l) in B for c in C for l in G.values())]; fam = [M[m]["family"] for m in ms]; U = sorted(set(fam)); N = 4000; rng = np.random.default_rng(0)
W = np.vstack([np.ones(32), rng.multinomial(32, np.ones(32) / 32, N)]); FW = np.vstack([np.ones(len(U)), rng.multinomial(len(U), np.ones(len(U)) / len(U), N)])
print("ref", git("rev-parse", "--short", ref).strip(), "models", dict(zip(ms, fam)))
D = {}
for c in C:
    for m in ms:
        e = S.lkl(M[m], c, "eng", 16, W)
        for l, k in S.LANGS.items():
            lv = [L for L in LV if (c, k, L) in M[m]["T"]]; add = np.log(B[m, c, k][1] / B[m, c, "eng"][1])
            D[c, m, l] = crossing(np.log2(lv), np.stack([S.lkl(M[m], c, k, L, W) for L in lv], -1) + add, e)[0] - 4
            if c == "ntrex": assert abs(D[c, m, l][0] - fig[m, l]) < 2e-3, (m, l, D[c, m, l][0], fig[m, l])
def fm(f):
    z = np.array([np.mean([f(m) for m, g in zip(ms, fam) if g == u], 0) for u in U]); p = z.mean(0); w = np.einsum("fu,uf->f", FW, z) / len(U)
    q = lambda v: f"[{np.nanpercentile(v[1:], 2.5):+.2f}, {np.nanpercentile(v[1:], 97.5):+.2f}]"; return f"{p[0]:+.3f} windows {q(p)} families and windows {q(w)}"
for l in S.LANGS:
    for c in C: print(l, c, fm(lambda m: D[c, m, l]), "by model", [round(float(D[c, m, l][0]), 2) for m in ms])
    print(l, "ntrex minus wmt24pp", fm(lambda m: D["ntrex", m, l] - D["wmt24pp", m, l]))
O = [l for l in S.LANGS if l not in ("PL", "CS")]
for l in ("PL", "CS"):
    for c in C: print(l, "minus mean of DE BG UK TR EL,", c, fm(lambda m: D[c, m, l] - np.mean([D[c, m, o] for o in O], 0)))
