#!/usr/bin/env python3
"""Own recount of the third sibling pair (bits ef3ff65c): Bielik-7B taught Polish, LeoLM-7B taught German, base Mistral-7B; quantized CACHE, delta per token at the KL of English at 16 levels.
Not repeated (checked first): upper limit of the mean < 0.12. Repeated: lower limit > 0 for both languages. Bootstrap over 32 windows, paired. bits_support.py was not used.
    python3 scripts/recount_siblings7.py [git ref]"""
import csv, io, sys, numpy as np
from recount_bits import git, crossing
REF = sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-22-bits"; D = "results/2026-12-22_support/data"; L = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell"); LV = (8, 11, 16, 23, 32, 64)
rng = np.random.default_rng(0); ix = np.vstack([np.arange(32), rng.integers(0, 32, (10000, 32))]); sh = lambda v: f"{v[0]:+.3f} [{np.nanpercentile(v[1:], 2.5):+.3f}, {np.nanpercentile(v[1:], 97.5):+.3f}]"
print("bits", git("rev-parse", "--short", REF).strip()); P, G, B = "bielik-7b", "leolm-7b", "mistral-7b"
RAW = {m: list(csv.DictReader(io.StringIO(git("show", f"{REF}:{D}/{m}.legacy32/windows.csv")))) for m in (P, G, B)}
for C in ("ntrex", "wmt24pp"):
    X, K = {}, {}
    for m, rows in RAW.items():
        W = {}
        for r in rows:
            if r["corpus"] == C and r["variant"] == "a" and not r["partner"] and r["scheme"][0] == "u": W.setdefault((r["lang"], r["scheme"]), {})[int(r["window"])] = (float(r["n"]), float(r["kl"]))
        A = {k: np.array([v[i] for i in range(32)]) for k, v in W.items()}
        if not A: print("  no rows", m, C); continue
        lv = [x for x in LV if ("eng", f"u{x}") in A]; f = lambda l, x: np.log(A[l, f"u{x}"][ix, 1].sum(1) / A[l, f"u{x}"][ix, 0].sum(1))
        for l in ("eng", *L): K[m, l] = f(l, 16) / np.log(4)          # half log2 of the KL per token
        for l in L: X[m, l] = crossing(np.log2(lv), np.stack([f(l, x) for x in lv], 1), f("eng", 16))[0] - 4
    d = {l: X[G, l] - X[P, l] for l in L}; p, g = d["pol"], -d["deu"]; mean = (p + g) / 2; lo = [np.nanpercentile(v[1:], 2.5) for v in (p, g)]
    print(f"== {C}\n  PL cheaper in Bielik {sh(p)} | DE cheaper in LeoLM {sh(g)} | mean {sh(mean)} | rule:", "not repeated" if np.nanpercentile(mean[1:], 97.5) < .12 else "REPEATED" if min(lo) > 0 else "undetermined")
    print("  languages neither was taught, LeoLM minus Bielik:", {l: round(float(d[l][0]), 2) for l in L if l not in ("pol", "deu")})
    print("  surcharge", {m: {l: round(float(X[m, l][0]), 2) for l in L} for m in (B, P, G) if (m, "pol") in X})
    if (B, "pol") in K:
        own = -((K[P, "pol"] - K[B, "pol"]) + (K[G, "deu"] - K[B, "deu"])) / 2; oth = ((K[G, "pol"] - K[B, "pol"]) + (K[P, "deu"] - K[B, "deu"])) / 2
        print(f"  against the base, half log2 KL at 16 levels: taught language falls {sh(own)}, the same language in the sibling rises {sh(oth)}, own share {own[0]/(own[0]+oth[0]):.2f}; English changes", {m: round(float((K[m, 'eng'] - K[B, 'eng'])[0]), 2) for m in (P, G)})
