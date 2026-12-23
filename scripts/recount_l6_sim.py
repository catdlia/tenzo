#!/usr/bin/env python3
"""Own recount of the simulator part of L6 (fix, engine_test_*): ln KL per token of the plan minus q5_0; window bootstrap."""
import csv, io, numpy as np
from recount_bits import git
R = "origin/claude/2026-12-22-fix"; D = "results/2026-12-22_fix/data/eurollm-1.7b/engine_test_"; rng = np.random.default_rng(0)
for c in ("ntrex", "flores"):
    for l in ("eng", "ukr", "pol"):
        T = {}
        for r in csv.DictReader(io.StringIO(git("show", f"{R}:{D}{c}_{l}.csv"))): T.setdefault(r["scheme"], {})[int(r["window"])] = (float(r["kl_sum"]), int(r["n"]))
        w = sorted(next(iter(T.values()))); A = {s: np.array([v[i] for i in w]) for s, v in T.items()}; b = next(s for s in A if "q5_0" in s and "@" not in s); f = lambda s, i: np.log(A[s][i, 0].sum() / A[s][i, 1].sum()); ix = rng.integers(0, len(w), (4000, len(w))); al = np.arange(len(w))
        print(c, l, len(w), "windows;", "  ".join(f"{s} minus {b}: {f(s, al) - f(b, al):+.3f} [{lo:+.3f}, {hi:+.3f}]" for s in A if s != b and s.startswith("E") for lo, hi in [np.percentile([f(s, i) - f(b, i) for i in ix], [2.5, 97.5])]), "| schemes", *A)
