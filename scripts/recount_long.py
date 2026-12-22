#!/usr/bin/env python3
"""Own recount of L1 and L2 of results/2026-12-22_long/PLAN.md (branch long) from blocks.csv. delta = bits of the language at the KL per token of English with 16 levels in the same arm, minus 4;
curve of u8, u16, u32 (3, 4, 5 bits), linear outside. Model intervals: bootstrap over documents; the verdict (t over families) is printed from 4 models."""
import csv, io, sys
import numpy as np
from recount_bits import git
ref = sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-22-long"; D = "results/2026-12-22_long/data"; X = {}
for f in git("ls-tree", "-r", "--name-only", ref, D).split():
    if f.endswith("/blocks.csv"):
        for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{f}"))): X.setdefault(r["model"], {}).setdefault((r["lang"], r["arm"], r["scheme"]), {})[int(r["window"])] = (float(r["kl_sum"]), int(r["n"]))
ARMS = ("A256", "A512", "A1024", "A2048", "A4096", "F4096", "P4096"); LG = ("ukr", "pol", "ces", "deu"); rng = np.random.default_rng(0); T975 = {3: 3.182, 4: 2.776}
print("long", git("rev-parse", "--short", ref).strip()); M = []
for m, d in sorted(X.items()):
    W = sorted(d["eng", "A256", "u16"]); assert all(sorted(v) == W for k, v in d.items() if k[2] in ("u8", "u16", "u32")), m
    A = {k: np.array([v[w] for w in W]) for k, v in d.items() if k[2] in ("u8", "u16", "u32")}
    def lk(l, a, s, i, text=False): v = A[l, a, s][i].sum(0); return np.log(v[0] if text else v[0] / v[1])
    def delta(l, a, i, text=False):
        y = lk("eng", a, "u16", i, text); c = [lk(l, a, s, i, text) for s in ("u8", "u16", "u32")]; j = 0 if y >= c[1] else 1
        return 3 + j + (c[j] - y) / (c[j] - c[j + 1]) - 4
    al = np.arange(len(W)); bs = rng.integers(0, len(W), (2000, len(W)))
    f = lambda i, t=False: np.mean([delta(l, "A4096", i, t) - delta(l, "A256", i, t) for l in LG])
    lo, hi = np.percentile([f(i) for i in bs], [2.5, 97.5]); tx = np.percentile([f(i, True) for i in bs], [2.5, 97.5])
    R = {l: lk(l, "A4096", "u16", al) - lk(l, "A256", "u16", al) for l in ("eng", *LG)}; M.append((f(al), R))
    print(f"\n{m}, {len(W)} documents"); print("arm    " + " ".join(f"{l:>7s}" for l in LG) + "    mean | KL per token of English, u16")
    for a in ARMS: v = [delta(l, a, al) for l in LG]; print(f"{a:6s} " + " ".join(f"{x:+7.3f}" for x in v) + f" {np.mean(v):+7.3f} | {np.exp(lk('eng', a, 'u16', al)):.5f}")
    print(f"L1 delta(A4096) - delta(A256): {f(al):+.3f} [{lo:+.3f}, {hi:+.3f}]; same text {f(al, True):+.3f} [{tx[0]:+.3f}, {tx[1]:+.3f}]")
    print("L2 ln KL(A4096)/KL(A256), u16:", {l: "%+.3f [%+.3f, %+.3f]" % (v, *np.percentile([lk(l, "A4096", "u16", i) - lk(l, "A256", "u16", i) for i in bs], [2.5, 97.5])) for l, v in R.items()})
n = len(M)
if n >= 4:
    t = lambda v: (np.mean(v), np.mean(v) - T975[n - 1] * np.std(v, ddof=1) / n ** .5, np.mean(v) + T975[n - 1] * np.std(v, ddof=1) / n ** .5)
    a, lo, hi = t([x[0] for x in M]); print(f"\nL1 over {n} families {a:+.3f} [{lo:+.3f}, {hi:+.3f}]:", "refuted" if hi < .1 else "confirmed" if lo > 0 and a >= .1 else "undetermined")
    q = {l: t([x[1][l] for x in M]) for l in ("eng", *LG)}; print("L2", {l: tuple(round(float(z), 3) for z in v) for l, v in q.items()}, "refuted" if any(v[2] < np.log(1.1) for v in q.values()) else "confirmed" if all(v[1] > 0 for v in q.values()) else "undetermined")
else: print(f"\nINTERIM: {n} model(s) of 5, no verdict")
