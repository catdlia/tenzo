#!/usr/bin/env python3
"""Own recount of F-T16 on its four models (plan calibrated without Slavic languages, budget 5) and of F-T15 with EuroLLM added to ALL five earlier models. ln KL per token, mean of UK PL CS BG, t interval over models. kv_alloc_mix.py was not opened.
Rule (HANDOFF of the fix branch, a30f96b0): W4 minus E upper limit < 0; W4 minus Xq upper limit < 0.05; at least four models, each corpus apart."""
import csv, io, numpy as np
from scipy.stats import t as td
from recount_bits import git
FIX = ("a30f96b0", "results/2026-12-22_fix/data"); AGY = ("671a6045", "results/2026-12-24_agy/ft16"); SL = ("ukr", "pol", "ces", "bul"); rng = np.random.default_rng(0)
F = {}
for R, D in (FIX, AGY):
    for f in git("ls-tree", "-r", "--name-only", R, D).split():
        p = f.split("/")
        if p[-1].endswith(".csv") and p[-1].split("_")[0] in ("far", "mix"): F.setdefault((p[-1][:3], p[-2]), {}).setdefault(p[-1], (R, f))
def load(tag, m, C, win):
    W = {}
    for l in SL:
        for r in csv.DictReader(io.StringIO(git("show", "{}:{}".format(*F[tag, m][f"{tag}_{C}_{l}.csv"])))):
            if int(r["window"]) in win: W.setdefault((r["scheme"], l), {})[int(r["window"])] = float(r["kl_sum"]), int(r["n"])
    return {k: np.array([v[w] for w in win]) for k, v in W.items()}
for tag, pairs in (("far", (("W4", "E"), ("W4", "Xq"), ("W3", "E"), ("Le", "E"), ("Xq", "E"))), ("mix", (("Nq", "E"), ("Nq", "Xq"), ("Xq", "E")))):
    ms = sorted(m for t, m in F if t == tag)
    for C, win in (("ntrex", range(16, 32)), ("flores", range(32))):
        A = {m: load(tag, m, C, win) for m in ms}; ix = np.vstack([np.arange(len(win)), rng.integers(0, len(win), (2000, len(win)))]); print("==", tag, C, len(ms), "models:", *ms)
        for a, b in pairs:
            v = []
            for m in ms: lk = lambda s, l: np.log(A[m][s + "@5", l][ix, 0].sum(1) / A[m][s + "@5", l][ix, 1].sum(1)); v.append(np.mean([lk(a, l) - lk(b, l) for l in SL], 0))
            x = np.array([z[0] for z in v]); h = td.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
            print(f"  {a} minus {b}: {x.mean():+.3f} t [{x.mean() - h:+.3f}, {x.mean() + h:+.3f}] |", " ".join(f"{z[0]:+.3f} [{np.percentile(z[1:], 2.5):+.3f}, {np.percentile(z[1:], 97.5):+.3f}]" for z in v))
