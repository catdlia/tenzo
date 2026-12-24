#!/usr/bin/env python3
"""Siblings without the English anchor: half log2 of the KL per token at 16 levels, the same language in two siblings (description, after the data). The English of each model enters no number here.
    python3 scripts/recount_siblings_raw.py"""
import csv, io, numpy as np
from recount_bits import git
rng = np.random.default_rng(0); ix = np.vstack([np.arange(32), rng.integers(0, 32, (10000, 32))]); sh = lambda v: f"{v[0]:+.2f} [{np.percentile(v[1:], 2.5):+.2f}, {np.percentile(v[1:], 97.5):+.2f}]"
B, G = "origin/claude/2026-12-22-bits", "origin/claude/2026-12-23-big"; S = "results/2026-12-22_support"
print("bits", git("rev-parse", "--short", B).strip(), "big", git("rev-parse", "--short", G).strip())
def cache(ref, d, m, c):
    W = {}
    for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{d}/{m}.legacy32/windows.csv"))):
        if (r["corpus"], r["variant"], r["scheme"]) == (c, "a", "u16") and not r["partner"]: W.setdefault(r["lang"], {})[int(r["window"])] = (float(r["n"]), float(r["kl"]))
    return W
def weights(m):
    W = {}
    for f in git("ls-tree", "-r", "--name-only", B, f"{S}/wq_siblings").split():
        if f"/{m}." in f and "/ntrexwq_" in f:
            for r in csv.DictReader(io.StringIO(git("show", f"{B}:{f}"))):
                if r["scheme"] == "w16": W.setdefault(f.rsplit("_", 1)[1][:-4], {})[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]))
    return W
def show(name, a, la, b, lb):
    k = lambda W: {l: (lambda t: np.log2(t[ix, 1].sum(1) / t[ix, 0].sum(1)) / 2)(np.array([v[i] for i in range(32)])) for l, v in W.items() if len(v) == 32}
    A, Z = k(a), k(b)
    if not {la, lb} <= set(A) & set(Z): print(name, "missing"); return
    d = {l: Z[l] - A[l] for l in A if l in Z}; x, y = d[la], -d[lb]
    print(f"{name}: {la} {sh(x)} | {lb} {sh(y)} | mean {sh((x + y) / 2)} | not taught, second minus first:", {l: round(float(v[0]), 2) for l, v in d.items() if l not in (la, lb)})
D = f"{S}/data"
for c in ("ntrex", "wmt24pp"):
    show(f"cache 4B {c}", cache(B, D, "mamaylm-4b", c), "ukr", cache(B, D, "bggpt-4b", c), "bul")
    show(f"cache 9B {c}", cache(G, "results/2026-12-23_big/data_9b", "mamaylm-9b", c), "ukr", cache(G, "results/2026-12-23_big/data_9b", "bggpt-9b", c), "bul")
    show(f"cache 7B {c}", cache(B, D, "bielik-7b", c), "pol", cache(B, D, "leolm-7b", c), "deu")
for s in ("4b", "9b"): show(f"weights {s} ntrex", weights(f"mamaylm-{s}"), "ukr", weights(f"bggpt-{s}"), "bul")
