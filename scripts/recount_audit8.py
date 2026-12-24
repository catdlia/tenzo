#!/usr/bin/env python3
"""Two numbers asked for by the audit of the long paper (critic, 32d9cbc4): the 9B siblings on NTREX without window 3, and Qwen3-8B for the same text at every English reference level. Descriptions, after the data."""
import itertools, numpy as np, sibling_table as T
from sibling_table import CODE, G, cache, sur
q = lambda v: f"{v[0]:+.3f} [{np.nanpercentile(v[1:], 2.5):+.3f}, {np.nanpercentile(v[1:], 97.5):+.3f}]"; full = T.ix; D = (G, "results/2026-12-23_big/data_9b"); a, b = (cache(D, m, "ntrex") for m in ("mamaylm-9b", "bggpt-9b")); rng = np.random.default_rng(0)
for name, keep in (("all windows", np.arange(32)), ("without window 3", np.array([i for i in range(32) if i != 3]))):
    T.ix = np.vstack([keep, keep[rng.integers(0, len(keep), (2000, len(keep)))]]); x, y = sur(a), sur(b); d = {l: y[l] - x[l] for l in x if l != "eng"}
    p = max((abs(d[s][0] - d[t][0]) / 2, CODE[s], CODE[t]) for s, t in itertools.combinations([l for l in d if l not in ("ukr", "bul")], 2)); print(f"9B cache ntrex, {name}: effect {q((d['ukr'] - d['bul']) / 2)} | placebo {p[0]:.3f} {p[1]}-{p[2]} | TR {q(d['tur'])}")
T.ix = full
import recount_support as S
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()): import recount_qwen8 as Q
t = Q.M[next(k for k in Q.M if k.startswith("qwen3-8b"))]["T"]
for L in (8, 11, 16, 23, 32): print(f"Qwen3-8B, same text, English at {L} levels: {q(Q.mean7(t, 1, L)[0])}")
