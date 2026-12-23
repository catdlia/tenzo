#!/usr/bin/env python3
"""Own recount of the sibling rule on the second base (bits 929e746): MamayLM-9B taught UK, BgGPT-9B taught BG, base Gemma-2-9B-it; one card, data of the big branch. delta per token at the KL of English at 16 levels.
Repeated: lower bound > 0 for both languages. Not repeated: upper bound of the mean < 0.12. Window bootstrap, paired. bits_support.py was not opened."""
import csv, io, sys, numpy as np
from recount_bits import git, crossing
REF = sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-23-big"; D = "results/2026-12-23_big/data_9b"; L = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell"); LV = (8, 11, 16, 23, 32, 64); rng = np.random.default_rng(0); ix = np.vstack([np.arange(32), rng.integers(0, 32, (10000, 32))])
print("big", git("rev-parse", "--short", REF).strip())
RAW = {m: list(csv.DictReader(io.StringIO(git("show", f"{REF}:{D}/{m}.legacy32/windows.csv")))) for m in ("mamaylm-9b", "bggpt-9b", "gemma-2-9b-it")}
for C in ("ntrex", "wmt24pp"):
    X = {}; K = {}
    for m, rows in RAW.items():
        W = {}
        for r in rows:
            if r["corpus"] == C and r["variant"] == "a" and not r["partner"] and r["scheme"][0] == "u": W.setdefault((r["lang"], r["scheme"]), {})[int(r["window"])] = (float(r["n"]), float(r["kl"]))
        A = {k: np.array([v[i] for i in range(32)]) for k, v in W.items()}; lv = [x for x in LV if ("eng", f"u{x}") in A]; f = lambda l, x: np.log(A[l, f"u{x}"][ix, 1].sum(1) / A[l, f"u{x}"][ix, 0].sum(1)); e = f("eng", 16)
        for l in L: X[m, l] = crossing(np.log2(lv), np.stack([f(l, x) for x in lv], 1), e)[0] - 4
        for l in ("eng", *L): K[m, l] = np.exp(f(l, 16)[0])
    sh = lambda v: f"{v[0]:+.3f} [{np.nanpercentile(v[1:], 2.5):+.3f}, {np.nanpercentile(v[1:], 97.5):+.3f}]"; print("==", C)
    d = {l: X["bggpt-9b", l] - X["mamaylm-9b", l] for l in L}; u, b = d["ukr"], -d["bul"]; mean = (u + b) / 2; lo = [np.nanpercentile(v[1:], 2.5) for v in (u, b)]
    print("  UK cheaper in MamayLM", sh(u), "| BG cheaper in BgGPT", sh(b), "| mean", sh(mean), "| rule:", "REPEATED" if min(lo) > 0 else "not repeated" if np.nanpercentile(mean[1:], 97.5) < .12 else "undetermined")
    print("  other languages, BgGPT minus MamayLM", {l: round(float(d[l][0]), 3) for l in L if l not in ("ukr", "bul")})
    for m, l in (("mamaylm-9b", "ukr"), ("bggpt-9b", "bul")): print(f"  {m} against the base, {l}: surcharge falls by {sh(X['gemma-2-9b-it', l] - X[m, l])}; KL at 16 levels after / before", {x: round(float(K[m, x] / K["gemma-2-9b-it", x]), 2) for x in ("eng", *L)})
