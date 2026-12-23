#!/usr/bin/env python3
"""Own recount of F-T16 (fix): plans calibrated without Slavic languages; ln KL minus the English plan and minus the own plan, mean of UK PL CS BG, window bootstrap."""
import csv, io, numpy as np
from recount_bits import git
R = "origin/claude/2026-12-22-fix"; D = "results/2026-12-22_fix/data"; SL = ("ukr", "pol", "ces", "bul"); rng = np.random.default_rng(0); names = git("ls-tree", "-r", "--name-only", R, D).split()
for m in sorted({f.split("/")[3] for f in names if "/far_" in f}):
    for C, win in (("ntrex", range(16, 32)), ("flores", range(32))):
        W = {}
        for f in names:
            if f.startswith(f"{D}/{m}/far_{C}_") and f.endswith(".csv"):
                for r in csv.DictReader(io.StringIO(git("show", f"{R}:{f}"))): W.setdefault((r["scheme"], r["lang"]), {})[int(r["window"])] = (float(r["kl_sum"]), int(r["n"]))
        if not W: continue
        A = {k: np.array([v[w] for w in win]) for k, v in W.items()}; ix = rng.integers(0, len(win), (4000, len(win))); lk = lambda s, l, i: np.log(A[s, l][i, 0].sum(-1) / A[s, l][i, 1].sum(-1)); al = np.arange(len(win)); print("==", m, C)
        for s in dict.fromkeys(k[0] for k in A):
            if s.endswith("@5") and s not in ("E@5",): print(f"  {s:8s}", "  ".join(f"minus {b} {np.mean([lk(s, l, al) - lk(b, l, al) for l in SL]):+.3f} [{lo:+.3f}, {hi:+.3f}]" for b in ("E@5", "Xq@5") if b != s for lo, hi in [np.percentile(np.mean([lk(s, l, ix) - lk(b, l, ix) for l in SL], 0), [2.5, 97.5])]))
