#!/usr/bin/env python3
"""Own recount of D-A19 (support PLAN.md, section 23): siblings under other rotations of the quantizer. bits code of ds was not opened.
For each pair, corpus and rotation the section 15 rule: delta = bits above 4 at which the language has the KL per token English has at 16 levels;
effect of each taught language = surcharge in the sibling minus in its own model; not repeated: upper limit of the mean < 0.12 (first); repeated: lower limit > 0 in both; else undetermined.
Robust to rotation: rotations 1 and 2 repeated on both corpora. Paired bootstrap over 32 windows, default_rng(0), 10000, one draw shared by all.
    python3 scripts/recount_da19.py"""
import csv, io, numpy as np
from recount_bits import git, crossing
CL, BI = "cd3431cb", "origin/claude/2026-12-22-bits"; LV = (8, 11, 16, 23, 32, 64)
rng = np.random.default_rng(0); ix = np.vstack([np.arange(32), rng.integers(0, 32, (10000, 32))])
q = lambda v: f"{v[0]:+.3f} [{np.nanpercentile(v[1:], 2.5):+.3f}, {np.nanpercentile(v[1:], 97.5):+.3f}]"; lo = lambda v: np.nanpercentile(v[1:], 2.5); hi = lambda v: np.nanpercentile(v[1:], 97.5)
def new(ref, path):
    A = {}
    for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{path}/windows.csv"))): A.setdefault((r["corpus"], r["lang"], r["scheme"]), {})[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]))
    return {k: np.array([v[i] for i in range(32)]) for k, v in A.items()}
def old(ref, path):
    A = {}
    for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{path}/windows.csv"))):
        if r["variant"] == "a" and not r["partner"] and r["scheme"][0] in "uf": A.setdefault((r["corpus"], r["lang"], r["scheme"]), {})[int(r["window"])] = (float(r["n"]), float(r["kl"]))
    return {k: np.array([v[i] for i in range(32)]) for k, v in A.items() if len(v) == 32}
PAIRS = {"9B": (("mamaylm-9b", "ukr"), ("bggpt-9b", "bul"), lambda m: (CL, f"results/2026-12-22_req/core_da18/{m}", new)),
         "7B": (("bielik-7b", "pol"), ("leolm-7b", "deu"), lambda m: (BI, f"results/2026-12-22_support/data/{m}.legacy32", old))}
print("cloud", git("rev-parse", "--short", CL).strip(), "| bits", git("rev-parse", "--short", BI).strip())
for name, ((a, la), (b, lb), rot0) in PAIRS.items():
    out = {}
    for k in (0, 1, 2):
        R = {}
        for m in (a, b):
            ref, path, rd = rot0(m) if k == 0 else (CL, f"results/2026-12-22_req/core_da19/{m}/rot{k}", new); R[m] = rd(ref, path)
        for C in ("ntrex", "wmt24pp"):
            for l in ("eng", la, lb): assert np.array_equal(R[a][C, l, "u16"][:, 0], R[b][C, l, "u16"][:, 0]), (name, k, C, l)
            X = {}
            for m in (a, b):
                f = lambda l, x: np.log(R[m][C, l, f"u{x}"][ix, 1].sum(1) / R[m][C, l, f"u{x}"][ix, 0].sum(1))
                for l in (la, lb): X[m, l] = crossing(np.log2(LV), np.stack([f(l, x) for x in LV], 1), f("eng", 16))[0] - 4
            ea, eb = X[b, la] - X[a, la], X[a, lb] - X[b, lb]; E = (ea + eb) / 2
            v = "not repeated" if hi(E) < .12 else "repeated" if min(lo(ea), lo(eb)) > 0 else "undetermined"; out[k, C] = (E, v)
            print(f"{name} rot{k} {C:8s} {la} {q(ea)} | {lb} {q(eb)} | mean {q(E)} -> {v}")
    for C in ("ntrex", "wmt24pp"):
        d = max(abs(out[k, C][0][0] - out[0, C][0][0]) for k in (1, 2)); m3 = np.mean([out[k, C][0][0] for k in (0, 1, 2)])
        print(f"{name} {C}: max |effect(k) - effect(0)| {d:.3f}; mean of three {m3:.3f}")
    ok = all(out[k, C][1] == "repeated" for k in (1, 2) for C in ("ntrex", "wmt24pp"))
    print(f"{name}: ROBUST TO ROTATION" if ok else f"{name}: " + "; ".join(f"rot{k} {C} {out[k, C][1]}" for k in (1, 2) for C in ("ntrex", "wmt24pp") if out[k, C][1] != "repeated"))
