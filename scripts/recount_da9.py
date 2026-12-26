#!/usr/bin/env python3
"""Own recount of D-A9 (support PLAN.md, section 14): Q4_K_M of llama.cpp against the compressed cache on six more families. bits_gguf.py was not opened.
r = Pearson between delta_GGUF (half log2 [KL_lang / KL_EN] at Q4_K_M) and delta_cache (L=16) over seven languages within a model, mean over models;
bootstrap 10000, families then windows. Refuted: upper limit < 0.5 (first). Confirmed: lower limit > 0.5, rank correlation > 0 in at least 5 of 6, r on different windows > 0.5. Else undetermined.
    python3 scripts/recount_da9.py [git ref] [--all]   (--all: the twelve models of D-A7 and D-A9 together, description)"""
import csv, io, json, sys
import numpy as np
import recount_support as S
from recount_bits import git
a = [x for x in sys.argv[1:] if not x.startswith("--")]; ref = a[0] if a else "1c5df35b"; D = "results/2026-12-22_support/gguf"; K = list(S.LANGS.values()); G = list(S.LANGS); AL = ["eng", *K]
SIX = ("eurollm-1.7b", "olmo-2-1b", "qwen3-1.7b", "smollm3-3b", "llama-3.2-3b", "gemma-3-4b-pt")
X = {}
for d in sorted({f.rsplit("/", 1)[0] for f in git("ls-tree", "-r", "--name-only", ref, D).split() if f.endswith(".csv")}):
    n = d.rsplit("/", 1)[1]
    if "failed" in n or not n.endswith(".cuda") or ("--all" not in sys.argv and n[:-5] not in SIX): continue
    m = json.loads(git("show", f"{ref}:{d}/meta.json")); repo = S.norm(m.get("repo") or m["model"]); A = {}
    for l in AL:
        for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{d}/ntrexgguf_{l}.csv"))): A.setdefault((l, r["scheme"]), np.full((32, 2), np.nan))[int(r["window"])] = float(r["n"]), float(r["kl_sum"])
    assert np.isfinite(A["eng", "Q4_K_M"]).all() and all(np.isfinite(A[l, "Q4_K_M"]).all() for l in K), n
    X[repo] = (n, A)
M = S.load(ref); ms = sorted(X); assert all(m in M for m in ms), [m for m in ms if m not in M]; fam = [M[m]["family"] for m in ms]; F = sorted(set(fam)); nm = len(ms)
print("ref", git("rev-parse", "--short", ref).strip(), nm, "models:", ", ".join(f"{X[m][0]} ({f})" for m, f in zip(ms, fam)))
one = np.ones((1, 32)); rng = np.random.default_rng(0); N = 10000; W = np.vstack([np.bincount(i, minlength=32) for i in rng.integers(0, 32, (N, 32))]).astype(float)
pf = rng.integers(0, len(F), (len(F), N)); q = lambda v: np.percentile(v, [2.5, 97.5])
kl = lambda m, l, w: (w @ X[m][1][l, "Q4_K_M"][:, 1]) / (w @ X[m][1][l, "Q4_K_M"][:, 0])
dg = lambda m, w: np.stack([.5 * np.log2(kl(m, k, w) / kl(m, "eng", w)) for k in K], 1); dc = lambda m, w: np.stack([S.bits(M[m], "ntrex", k, w) for k in K], 1)
c_ = lambda a: a - a.mean(-1, keepdims=True); cor = lambda a, b: (c_(a) * c_(b)).sum(-1) / np.sqrt((c_(a) ** 2).sum(-1) * (c_(b) ** 2).sum(-1)); rank = lambda v: v.argsort(-1).argsort(-1).astype(float)
g = np.array([dg(m, one)[0] for m in ms]); c = np.array([dc(m, one)[0] for m in ms]); r = cor(g, c)
rb = np.stack([cor(dg(m, W), dc(m, W)) for m in ms])                      # models x N, windows resampled
fm = np.stack([rb[[i for i, f in enumerate(fam) if f == u]].mean(0) for u in F])  # families x N
boot = np.take_along_axis(fm, pf, 0).mean(0); lo, hi = q(boot)
point = np.mean([r[[i for i, f in enumerate(fam) if f == u]].mean() for u in F])
rho = cor(rank(g), rank(c)); ev = (np.arange(32) % 2 == 0)[None].astype(float); od = 1 - ev
two = np.array([(cor(dg(m, ev), dc(m, od))[0] + cor(dg(m, od), dc(m, ev))[0]) / 2 for m in ms])
v = "REFUTED" if hi < .5 else "CONFIRMED" if lo > .5 and (rho > 0).sum() >= 5 and two.mean() > .5 else "undetermined"
print(f"r(Q4_K_M, cache) {point:+.3f} [{lo:+.3f}, {hi:+.3f}] | by model", " ".join(f"{X[m][0][:-5]} {x:+.2f}" for m, x in zip(ms, r)))
print(f"rank correlation > 0 in {(rho > 0).sum()} of {nm}; different windows {two.mean():+.3f}" + ("" if "--all" in sys.argv else f" -> RULE: {v}"))
for i, m in enumerate(ms):
    k = [j for j in range(nm) if j != i]; print(f"  without {X[m][0][:-5]:16s} {np.mean([r[j] for j in k]):+.3f} [lower {q(np.take_along_axis(np.stack([rb[[j for j in k if fam[j] == u]].mean(0) for u in sorted(set(fam[j] for j in k))]), rng.integers(0, len(set(fam[j] for j in k)), (len(set(fam[j] for j in k)), N)), 0).mean(0))[0]:+.3f}]")
for m, a_, b_ in zip(ms, g, c): print(f"  {X[m][0][:-5]:16s} Q4_K_M", " ".join(f"{l} {x:+.2f}" for l, x in zip(G, a_)), "| cache", " ".join(f"{l} {x:+.2f}" for l, x in zip(G, b_)))
