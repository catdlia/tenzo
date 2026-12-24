#!/usr/bin/env python3
"""Own recount of the third sibling pair under quantized WEIGHTS (Bielik-7B, LeoLM-7B; base Mistral-7B; rule of ef3ff65c, before the data), from the window sums of the big branch. The scripts of core and critic were not opened.
Rule, checks and measure as in recount_siblings_weights.py. Usage: recount_siblings7_weights.py [git ref]"""
import csv, io, json, sys, numpy as np
from recount_bits import git, crossing
REF = sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-23-big"; D = "results/2026-12-23_big/wq_7b"; LV = (8, 11, 16, 23, 32, 64); G = ("eng", "pol", "deu", "ukr"); rng = np.random.default_rng(5)
def draw(w): w = np.array(list(w)); return np.vstack([w, w[rng.integers(0, len(w), (10000, len(w)))]]) if len(w) else None
q = lambda v: f"{v[0]:+.3f} [{np.nanpercentile(v[1:], 2.5):+.3f}, {np.nanpercentile(v[1:], 97.5):+.3f}]"; A, N = {}, {}; print("big", git("rev-parse", "--short", REF).strip())
for m in ("bielik-7b", "leolm-7b"):
    for l in G:
        for r in csv.DictReader(io.StringIO(git("show", f"{REF}:{D}/{m}.legacy32/ntrexwq_{l}.csv"))):
            if r["scheme"][0] == "w": A.setdefault((m, l, int(r["scheme"][1:])), np.full((32, 2), np.nan))[int(r["window"])] = float(r["n"]), float(r["kl_sum"])
    assert all(np.isfinite(A[m, l, x]).all() for l in G for x in LV)
    for l in G: y = [A[m, l, x][:, 1].sum() for x in LV]; assert all(a > b for a, b in zip(y, y[1:])), (m, l)
assert all((A["bielik-7b", l, 16][:, 0] == A["leolm-7b", l, 16][:, 0]).all() for l in G); print("gates: 32 windows, six levels, KL falls, same token counts in both models")
for name, w in (("all 32 windows", range(32)), ("windows 0-22", range(23)), ("windows 23-31, no no-break spaces", range(23, 32))):
    ix = draw(w); f = lambda m, l, x: np.log(A[m, l, x][ix, 1].sum(1) / A[m, l, x][ix, 0].sum(1)); s = lambda m, l: crossing(np.log2(LV), np.stack([f(m, l, x) for x in LV], 1), f(m, "eng", 16))[0] - 4
    d = {l: s("leolm-7b", l) - s("bielik-7b", l) for l in G[1:]}; e = {l: (f("leolm-7b", l, 16) - f("bielik-7b", l, 16)) / np.log(4) for l in G}; p, g = d["pol"], -d["deu"]; m = (p + g) / 2; lo = [np.nanpercentile(v[1:], 2.5) for v in (p, g)]
    print(f"== {name}\n  PL cheaper in Bielik {q(p)} | DE cheaper in LeoLM {q(g)} | mean {q(m)} | rule: {'not repeated' if np.nanpercentile(m[1:], 97.5) < .12 else 'REPEATED' if min(lo) > 0 else 'undetermined'}")
    print(f"  UK, taught to neither: LeoLM minus Bielik {q(d['ukr'])} | DE beyond UK {q(g + d['ukr'])} | PL beyond UK {q(p - d['ukr'])}")
    print(f"  without the English reference, half log2 of KL per token: PL {q(e['pol'])} | DE {q(-e['deu'])} | mean {q((e['pol'] - e['deu']) / 2)} | UK {q(e['ukr'])} | EN {q(e['eng'])}")
