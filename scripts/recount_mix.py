#!/usr/bin/env python3
"""Own recount of F-T15 (fix): plans from a mixture of languages at equal calibration volume, budget 5. ln KL per token, mean of UK PL CS BG, t interval over models."""
import csv, io, numpy as np
from scipy.stats import t as td
from recount_bits import git
R = "origin/claude/2026-12-22-fix"; D = "results/2026-12-22_fix/data"; SL = ("ukr", "pol", "ces", "bul"); names = git("ls-tree", "-r", "--name-only", R, D).split(); print("fix", git("rev-parse", "--short", R).strip())
def ti(n, v): v = np.array(v); h = td.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5; print(f"  {n:34s} {v.mean():+.3f} t [{v.mean() - h:+.3f}, {v.mean() + h:+.3f}] |", " ".join(f"{x:+.3f}" for x in v))
for C, win in (("ntrex", range(16, 32)), ("flores", range(32))):
    W = {}
    for f in names:
        q = f.split("/")
        if q[-1].startswith(f"mix_{C}_") and q[-1].endswith(".csv"):
            for r in csv.DictReader(io.StringIO(git("show", f"{R}:{f}"))):
                if int(r["window"]) in win: a = W.setdefault((q[3], r["lang"], r["scheme"]), [0., 0, 0]); a[0] += float(r["kl_sum"]); a[1] += int(r["n"]); a[2] += 1
    assert all(a[2] == len(win) for a in W.values()); ms = sorted({k[0] for k in W}); lk = lambda m, l, s: np.log(W[m, l, s][0] / W[m, l, s][1]); print("==", C, *ms)
    for a, b in (("Nq", "E"), ("Nq", "Xq"), ("Mq", "E"), ("Mq", "Xq"), ("Xq", "E"), ("N", "E")):
        a, b = a + "@5", b + "@5"
        ti(f"{a} minus {b}", [np.mean([lk(m, l, a) - lk(m, l, b) for l in SL]) for m in ms])
    for l in SL: ti(f"Nq minus E, {l}", [lk(m, l, "Nq@5") - lk(m, l, "E@5") for m in ms])
