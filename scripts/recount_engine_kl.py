#!/usr/bin/env python3
"""Own recount of KL inside llama.cpp (fix, engine/kl/*.csv): KL per token against the f16 cache, ln ratio of the plan E to q5_0 and of K0 to q4_0, window bootstrap."""
import csv, numpy as np
from recount_bits import git
R = "origin/claude/2026-12-22-fix"; D = "results/2026-12-22_fix/engine/kl"; rng = np.random.default_rng(0)
for f in git("ls-tree", "-r", "--name-only", R, D).split():
    if not f.endswith(".csv"): continue
    t = git("show", f"{R}:{f}").splitlines(); print("==", f.rsplit("/", 1)[1], *[x[2:] for x in t if x[0] == "#"]); T = {}
    for r in csv.DictReader(x for x in t if x[0] != "#"): T.setdefault((r["lang"], r["scheme"]), {})[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]))
    for l in dict.fromkeys(k[0] for k in T):
        S = [k[1] for k in T if k[0] == l]; w = sorted(T[l, S[0]]); A = {s: np.array([T[l, s][i] for i in w]) for s in S}; ix = rng.integers(0, len(w), (4000, len(w)))
        m = lambda s, i=slice(None): A[s][i, 1].sum(-1) / A[s][i, 0].sum(-1); out = []
        for a, b in (("E", "q5_0"), ("K0", "q4_0")):
            if a in A and b in A: q = np.percentile(np.log(m(a, ix) / m(b, ix)), [2.5, 97.5]); out.append(f"ln {a}/{b} {np.log(m(a) / m(b)):+.2f} [{q[0]:+.2f}, {q[1]:+.2f}], better in {(A[a][:, 1] < A[b][:, 1]).sum()} of {len(w)}")
        print(f"  {l} {len(w)} windows", " ".join(f"{s} {m(s):.4f}" for s in S), "|", "; ".join(out))
