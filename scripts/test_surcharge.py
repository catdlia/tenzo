#!/usr/bin/env python3
"""Test of the frozen rule results/paper/PREDICT_RULE.md on models outside the fit: not adapted, not Qwen2.5, all seven languages on NTREX.
Coefficients are read from predict_surcharge_fit.json and never refitted. Usage: test_surcharge.py [--ref REF]"""
import argparse, json
import numpy as np
from recount_bits import ROOT
import predict_surcharge as P

a = argparse.ArgumentParser(); a.add_argument("--ref", default="origin/claude/2026-12-22-bits"); ref = a.parse_args().ref
fit = json.load(open(ROOT / "results/paper/predict_surcharge_fit.json")); F = fit["coef"]; old = {r[1] for r in fit["cells"]}; oldfam = {r[0] for r in fit["cells"]}
c = [r for r in P.cells(ref) if r[1] not in old]; n = {m: sum(r[1] == m for r in c) for m in {r[1] for r in c}}
print("left out, fewer than seven languages:", sorted(m for m in n if n[m] < 7)); c = [r for r in c if n[r[1]] == 7]


def report(c, name):
    ms = sorted({(r[0], r[1]) for r in c}); fams = sorted({f for f, _ in ms})
    if not ms: return print(name, "no models")
    E = {}; top = 0; print(f"== {name}: {len(ms)} models, families {fams}")
    for f, m in ms:
        t = [r for r in c if r[1] == m]; e = {k: float(v.mean()) for k, v in P.errors(t, F).items()}; E.setdefault(f, []).append(e); worst, guess = max(t, key=lambda r: r[3])[2], max(t, key=lambda r: r[4])[2]; top += worst == guess
        print(f"  {m}: MAE", {k: round(v, 3) for k, v in e.items()}, f"dearest {worst}, guessed {guess};", " ".join(f"{r[2]} {r[3]:+.2f}/{F['origin'][1] * r[4]:+.2f}" for r in t))
    G = {k: np.array([np.mean([e[k] for e in E[f]]) for f in fams]) for k in F}; d = G["origin"] - G["median"]; b = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1); hi = float(np.quantile(b, .975)); g, md = G["origin"].mean(), G["median"].mean()
    v = "exact" if g <= .10 and g < md else "rough but useful" if g < md and hi < 0 else "not usable"
    print("  mean over families", {k: round(float(x.mean()), 3) for k, x in G.items()}, f"upper bound of difference to median {hi:+.3f}; dearest language right in {top} of {len(ms)}; verdict: {'' if len(ms) >= 4 and len(fams) >= 3 else 'interim, '}{v}")


report(c, "all test models"); report([r for r in c if r[0] not in oldfam], "new families only")
