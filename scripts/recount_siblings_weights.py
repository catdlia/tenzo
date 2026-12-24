#!/usr/bin/env python3
"""Own recount of the sibling rule under quantized WEIGHTS (bits c4098da for 9B, c387046 for 4B, order of checks 5b0be049), from the window sums. bits_weights.py and sibw.py of the critic were not used.
Surcharge = bits above 4 a language needs for the KL per token of English at 16 levels of the weight grid. NTREX, 32 windows, bootstrap over windows, paired between the models.
Not repeated (checked first): upper limit of the mean < 0.12. Repeated: lower limit > 0 for both languages.
    python3 scripts/recount_siblings_weights.py [git ref]"""
import csv, io, sys, numpy as np
from recount_bits import git, crossing
REF = sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-22-bits"; D = "results/2026-12-22_support/wq_siblings"; LV = (8, 11, 16, 23, 32, 64)
rng = np.random.default_rng(0); ix = np.vstack([np.arange(32), rng.integers(0, 32, (10000, 32))])
print("bits", git("rev-parse", "--short", REF).strip())
files = git("ls-tree", "-r", "--name-only", REF, D).split()
def read(m):
    A = {}
    for f in files:
        if f"/{m}." not in f or "/ntrexwq_" not in f: continue
        for r in csv.DictReader(io.StringIO(git("show", f"{REF}:{f}"))):
            if r["scheme"][0] == "w": A.setdefault((f.rsplit("_", 1)[1][:-4], int(r["scheme"][1:])), {})[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]))
    return {k: np.array([v[i] for i in range(32)]) for k, v in A.items()}
sh = lambda v: f"{v[0]:+.3f} [{np.nanpercentile(v[1:], 2.5):+.3f}, {np.nanpercentile(v[1:], 97.5):+.3f}]"
for size, base in (("9b", "gemma-2-9b-it"), ("4b", "gemma-3-4b-it")):
    T = {m: read(m) for m in (f"mamaylm-{size}", f"bggpt-{size}", base)}; X = {}; K = {}
    for m, A in T.items():
        f = lambda l, x: np.log(A[l, x][ix, 1].sum(1) / A[l, x][ix, 0].sum(1))
        for l in sorted({l for l, _ in A}):
            K[m, l] = f(l, 16)[0]
            if l != "eng": X[m, l] = crossing(np.log2(LV), np.stack([f(l, x) for x in LV], 1), f("eng", 16))[0] - 4
    M, B = f"mamaylm-{size}", f"bggpt-{size}"; d = {l: X[B, l] - X[M, l] for m, l in X if m == M and (B, l) in X}; u, b = d["ukr"], -d["bul"]; mean = (u + b) / 2
    lo = [np.nanpercentile(v[1:], 2.5) for v in (u, b)]; v = "not repeated" if np.nanpercentile(mean[1:], 97.5) < .12 else "REPEATED" if min(lo) > 0 else "undetermined"
    print(f"== {size}, weights, NTREX\n  UK cheaper in MamayLM {sh(u)} | BG cheaper in BgGPT {sh(b)} | mean {sh(mean)} | rule: {v}")
    print("  other languages, BgGPT minus MamayLM:", {l: round(float(x[0]), 3) for l, x in d.items() if l not in ("ukr", "bul")})
    if (base, "ukr") in K:
        c = lambda m, l: K[m, l] - K[base, l]; own = c(M, "ukr") + c(B, "bul"); oth = c(M, "bul") + c(B, "ukr")
        print(f"  against the base, ln KL per token at 16 levels: own language {own/2:+.3f}, language of the sibling {oth/2:+.3f}, share of the own fall {-own/(oth-own):.2f}")
