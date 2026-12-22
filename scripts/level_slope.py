#!/usr/bin/env python3
"""Does output sensitivity (delta_noise = 0.5 log2((1-Sp2_X)/(1-Sp2_EN))) explain the LEVEL of the surcharge or its SLOPE against NLL? NTREX, L=16.
Also: is KL the half variance of the logit noise? Healthy, not adapted models. Usage: level_slope.py [ref]"""
import csv, io, json, sys
sys.path.insert(0, "scripts")
import numpy as np
import recount_support as S, recount_d6 as R, predict_surcharge as Q
from recount_bits import git
ref = sys.argv[1] if len(sys.argv) > 1 else "6229881"; c = Q.cells(ref); P = R.noise(ref); M = S.load(ref); one = np.ones((1, 32))
rows = [(*r, .5 * np.log2((1 - P[r[1], "ntrex", S.LANGS[r[2]]]) / (1 - P[r[1], "ntrex", "eng"]))) for r in c if (r[1], "ntrex", "eng") in P and (r[1], "ntrex", S.LANGS[r[2]]) in P]
print(f"{len(rows)} of {len(c)} cells have Sum p^2\nmodel language delta delta_noise residual")
for r in rows: print(f"{r[1]:22s} {r[2]} {r[3]:+.3f} {r[5]:+.3f} {r[3] - r[5]:+.3f}")
F = sorted({r[0] for r in rows}); g = lambda f, k: np.mean([[r[3], r[5], r[3] - r[5]][k] for r in rows if r[0] == f])
V = np.array([[g(f, k) for k in range(3)] for f in F]); rng = np.random.default_rng(0); ix = rng.integers(0, len(F), (10000, len(F)))
print("\nLEVEL, mean over families", F)
for k, n in enumerate(("delta", "delta_noise", "residual")): print(f"  {n:12s} {V[:, k].mean():+.3f} [{np.percentile(V[:, k][ix].mean(1), 2.5):+.3f}, {np.percentile(V[:, k][ix].mean(1), 97.5):+.3f}]; negative cells {sum([r[3], r[5], r[3] - r[5]][k] < 0 for r in rows)}/{len(rows)}")
print("\nSLOPE inside models (model constants only), per unit of ln NLL/char")
def slope(rs, k):
    ms = sorted({r[1] for r in rs}); dm = lambda z: np.concatenate([np.array([z(r) for r in rs if r[1] == m]) - np.mean([z(r) for r in rs if r[1] == m]) for m in ms]); x, y = dm(lambda r: r[4]), dm(lambda r: [r[3], r[5], r[3] - r[5]][k]); return x @ y / (x @ x)
full = [r for r in rows if sum(q[1] == r[1] for q in rows) == 7]; new = [r for r in full if r[0] not in R.SEEN]
for n, rs in (("all cells", rows), ("unseen families, 7 languages", new)):
    if not rs: continue
    fs = sorted({r[0] for r in rs}); by = {f: [r for r in rs if r[0] == f] for f in fs}; b = [slope(rs, k) for k in range(3)]; sh = []
    for d in rng.integers(0, len(fs), (2000, len(fs))):
        q = [(r[0], f"{r[1]}#{i}", *r[2:]) for i, j in enumerate(d) for r in by[fs[j]]]; a = slope(q, 0); sh.append(slope(q, 1) / a)
    print(f"  {n} ({len(fs)} families): delta {b[0]:+.2f} = delta_noise {b[1]:+.2f} + residual {b[2]:+.2f}; share of the slope due to delta_noise {b[1] / b[0]:.0%} [{np.percentile(sh, 2.5):.0%}, {np.percentile(sh, 97.5):.0%}]")
print("\nKL against 0.5 Var_p(dz), ratio KL/half variance, NTREX")
T = {}
for d in S.DIRS:
    for f in git("ls-tree", "-r", "--name-only", ref, d).split():
        if f.endswith("/tokens_summary.csv") and ".rot" not in f:
            m = S.norm(json.loads(git("show", f"{ref}:{f[:-18]}meta.json"))["repo"])
            for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{f}"))):
                g_ = next((x for x in S.LANGS if S.LANGS[x] == r["lang"]), "EN" if r["lang"] == "eng" else None)
                if r["corpus"] == "ntrex" and g_ and r["scheme"] in ("u8", "u16", "u32") and m in M and (("ntrex", r["lang"], int(r["scheme"][1:])) in M[m]["T"]): T[m, g_, int(r["scheme"][1:])] = float(np.exp(S.lkl(M[m], "ntrex", r["lang"], int(r["scheme"][1:]), one))[0]) / float(r["half_var_mean"])
for m in sorted({k[0] for k in T}):
    print(f"  {m:22s}", " | ".join(f"L={L}: " + " ".join(f"{l} {T[m, l, L]:.2f}" for l in ("EN", *S.LANGS) if (m, l, L) in T) for L in (16, 32)))
print("\nbits per halving: fall of ln KL per bit, should be ln 4 = 1.386 (slope of ln KL on log2 L, L = 8..64, NTREX)")
for m in sorted(M):
    s = {l: -np.polyfit([3, np.log2(11), 4, np.log2(23), 5, 6], [S.lkl(M[m], "ntrex", g, L, one)[0] for L in (8, 11, 16, 23, 32, 64)], 1)[0] for l, g in (("EN", "eng"), *S.LANGS.items()) if all(("ntrex", g, L) in M[m]["T"] for L in (8, 11, 16, 23, 32, 64))}
    print(f"  {m:22s}", " ".join(f"{l} {v:.2f}" for l, v in s.items()))
