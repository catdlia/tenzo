#!/usr/bin/env python3
"""Own recount of critic C9, points only: change of ln KL per token at 16 levels and of base NLL, adapted against base, NTREX; siblings per rotation."""
import csv, io, re, numpy as np, recount_support as S, recount_d6 as R
from recount_bits import git, crossing
B, BITS = "origin/claude/2026-12-23-big", "origin/claude/2026-12-22-bits"; L = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell"); LV = (8, 11, 16, 23, 32, 64)
def big(d):
    W, N = {}, {}
    for r in csv.DictReader(io.StringIO(git("show", f"{B}:{d}/windows.csv"))):
        if r["corpus"] == "ntrex" and r["variant"] == "a" and not r["partner"] and r["scheme"][0] == "u": a = W.setdefault((r["lang"], int(r["scheme"][1:])), [0, 0]); a[0] += float(r["kl"]); a[1] += float(r["n"])
    for r in csv.DictReader(io.StringIO(git("show", f"{B}:{d}/tokens_summary.csv"))):
        if r["corpus"] == "ntrex": N[r["lang"]] = float(r["nll_fp"])
    return {k: np.log(a[0] / a[1]) for k, a in W.items()}, N
def delta(W, l): lv = [x for x in LV if ("eng", x) in W and (l, x) in W]; return float(crossing(np.log2(lv), np.array([[W[l, x] for x in lv]]), np.array([W["eng", 16]]))[0][0]) - 4
root = "results/2026-12-23_big/data_9b"; M = {m: big(f"{root}/{m}.legacy32") for m in ("gemma-2-9b-it", "mamaylm-9b", "bggpt-9b")}
for m, own in (("mamaylm-9b", "ukr"), ("bggpt-9b", "bul")):
    d = {l: M[m][0][l, 16] - M["gemma-2-9b-it"][0][l, 16] for l in L}; n = {l: M[m][1][l] / M["gemma-2-9b-it"][1][l] for l in L}
    print(f"9B {m} against IT: ln KL own {own} {d[own]:+.2f}, mean of others {np.mean([v for l, v in d.items() if l != own]):+.2f}; NLL after / before", {l: round(v, 3) for l, v in n.items()})
dirs = sorted({f.rsplit("/", 1)[0] for f in git("ls-tree", "-r", "--name-only", B, root).split() if f.endswith("windows.csv")}); rot = {}
for d in dirs:
    n = d.rsplit("/", 1)[1]; m = next(x for x in M if n.startswith(x)); rot.setdefault(n[len(m):], {})[m] = d
for t, x in rot.items():
    if {"mamaylm-9b", "bggpt-9b"} <= set(x): a, b = big(x["mamaylm-9b"])[0], big(x["bggpt-9b"])[0]; u, g = delta(b, "ukr") - delta(a, "ukr"), delta(a, "bul") - delta(b, "bul"); print(f"siblings 9B, run {t}: UK {u:+.3f} BG {g:+.3f} mean {(u + g) / 2:+.3f}", {m: {l: round(delta(big(p)[0], l), 2) for l in ("ukr", "bul", "pol")} for m, p in x.items()})
A = S.load(BITS); one = np.ones((1, 32)); key = lambda s: next(m for m in A if s in m); f = lambda m, l: float(S.lkl(A[m], "ntrex", l, 16, one)[0])
for base in ("gemma-3-4b-it", "gemma-3-4b-pt"):
    for m, own in ((key("mamaylm-gemma-3-4b"), "ukr"), (key("bggpt-gemma-3-4b"), "bul")): d = {l: f(m, l) - f(base, l) for l in L}; print(f"4B {m[:18]} against {base[-2:]}: ln KL own {own} {d[own]:+.2f}, mean of others {np.mean([v for l, v in d.items() if l != own]):+.2f}")
