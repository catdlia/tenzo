#!/usr/bin/env python3
"""Check the data of the figure "who pays" (branch agent2/2026-12-24-agy, its script was not reused) against the source branches: half log2 of KL per token at 16 levels, adapted model over base, with 95 % over windows.
Usage: check_fig_who_pays.py [commit]"""
import csv, io, sys, numpy as np
from recount_bits import git
C = sys.argv[1] if len(sys.argv) > 1 else "008d79cf"; B, G = "origin/claude/2026-12-22-bits", "origin/claude/2026-12-23-big"; rng = np.random.default_rng(7); ix = np.vstack([np.arange(32), rng.integers(0, 32, (10000, 32))]); have = {}
for ref, d in ((B, "results/2026-12-22_support/data"), (B, "results/2026-12-22_bits/data"), (G, "results/2026-12-23_big/data_9b")):
    for f in git("ls-tree", "-r", "--name-only", ref, d).split():
        if f.endswith(".legacy32/windows.csv"): have[f.split("/")[-2].split(".legacy32")[0]] = (ref, f)   # the last one wins: 9B from big
MEM = {}
def load(m, c, l):
    if m not in MEM: MEM[m] = list(csv.DictReader(io.StringIO(git("show", ":".join(have[m])))))
    t = {int(r["window"]): (float(r["n"]), float(r["kl"])) for r in MEM[m] if (r["corpus"], r["variant"], r["scheme"], r["lang"]) == (c, "a", "u16", l) and not r["partner"]}; return np.array([t[i] for i in range(32)])
k = lambda a: a[ix, 1].sum(1) / a[ix, 0].sum(1); L = dict(UK="ukr", BG="bul", PL="pol", DE="deu"); worst = [0, 0]
for c in ("ntrex", "wmt24pp"):
    for r in csv.DictReader(io.StringIO(git("show", f"{C}:results/2026-12-24_agy/fig_who_pays/fig_who_pays_{c}.csv"))):
        l = L[r["lang"]]; b = k(load(r["base"], c, l)); out = []
        for w in ("taught", "sibling"):
            v = .5 * np.log2(k(load(r[w + "_model"], c, l)) / b); q = np.percentile(v[1:], [2.5, 97.5]); worst[0] = max(worst[0], abs(v[0] - float(r[w + "_bits"]))); worst[1] = max(worst[1], abs(q[0] - float(r[w + "_lo"])), abs(q[1] - float(r[w + "_hi"]))); out.append(f"{w} {v[0]:+.3f} [{q[0]:+.3f}, {q[1]:+.3f}]")
        print(c, r["base"], r["lang"], " | ".join(out))
print(f"figure {C}: largest difference of a point {worst[0]:.5f}, of an interval end {worst[1]:.4f}")
