#!/usr/bin/env python3
"""Row B2 (surcharge per token, 12 models of rule B1) on the NTREX windows 0-22, where core found no-break spaces in Polish, and 23-31, without them. Description, after the data; the verdict of B1 is not changed.
    python3 scripts/recount_nbsp_token.py [ref]"""
import sys, numpy as np, recount_bits as R
ref = R.git("rev-parse", sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-22-bits").strip(); M = {m: v for m, v in R.load(ref).items() if v["pool"]}; ms = list(M); fam = [M[m]["family"] for m in ms]; U = sorted(set(fam)); N = 4000; rng = np.random.default_rng(0)
F = np.vstack([np.ones(len(U)), rng.multinomial(len(U), np.ones(len(U)) / len(U), N)]) / len(U); print("ref", ref[:8], len(ms), "models", len(U), "families")
for name, ix in (("all 32", range(32)), ("0-22", range(23)), ("23-31", range(23, 32))):
    ix = np.array(list(ix)); W = np.zeros((N + 1, 32)); W[0, ix] = 1; W[1:, ix] = rng.multinomial(len(ix), np.ones(len(ix)) / len(ix), N); X = {}
    for l in ("deu", "ces", "pol", "bul", "ukr", "tur", "ell"):
        z = np.stack([R.delta(R.table(M[m], "ntrex", "a", l, 16), "ntrex", "a", l, 16, W)[0] for m in ms]); X[l] = np.stack([z[[f == u for f in fam]].mean(0) for u in U])
    q = lambda f: (lambda v: f"{v[0]:+.3f} [{np.nanpercentile(v[1:], 2.5):+.3f}, {np.nanpercentile(v[1:], 97.5):+.3f}]")(np.einsum("fu,uf->f", F, f))
    print(f"windows {name}:", " | ".join(f"{l} {q(X[l])}" for l in X)); print("   pol minus mean of deu bul ukr tur ell", q(X["pol"] - np.mean([X[l] for l in ("deu", "bul", "ukr", "tur", "ell")], 0)))
