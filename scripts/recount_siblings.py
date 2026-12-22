#!/usr/bin/env python3
"""Recount of D2_siblings (bits 900053f): two adaptations of one base; is each cheaper than its sibling in the language it was taught? delta per token at English L=16. Window bootstrap only: one pair of siblings."""
import sys
import numpy as np
import recount_support as S
from recount_bits import git
CORP = sys.argv[2] if len(sys.argv) > 2 else "ntrex"; ref = sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-22-bits"; M = S.load(ref); rng = np.random.default_rng(0); one = np.ones((1, 32))
W = np.stack([np.bincount(r, minlength=32) for r in rng.integers(0, 32, (10000, 32))]).astype(float); print("bits", git("rev-parse", "--short", ref).strip())
key = lambda s: next(m for m in M if s in m.lower()); a, b = key("mamaylm"), key("bggpt-gemma-3-4b") if any("bggpt-gemma-3-4b" in m for m in M) else key("bggpt-4b"); print("taught UK:", a, "| taught BG:", b)
D = {l: (float(S.bits(M[b], CORP, S.LANGS[l], one)[0] - S.bits(M[a], CORP, S.LANGS[l], one)[0]), S.bits(M[b], CORP, S.LANGS[l], W) - S.bits(M[a], CORP, S.LANGS[l], W)) for l in S.LANGS if S.bits(M[a], CORP, S.LANGS[l], one) is not None and S.bits(M[b], CORP, S.LANGS[l], one) is not None}
for l, (p, w) in D.items(): print(f"{l}: BgGPT minus MamayLM {p:+.3f} [{np.percentile(w, 2.5):+.3f}, {np.percentile(w, 97.5):+.3f}]", "(taught in MamayLM)" if l == "UK" else "(taught in BgGPT)" if l == "BG" else "")
m = (D["UK"][1] - D["BG"][1]) / 2; print(f"mean advantage of the taught language {(D['UK'][0] - D['BG'][0]) / 2:+.3f} [{np.percentile(m, 2.5):+.3f}, {np.percentile(m, 97.5):+.3f}]")
