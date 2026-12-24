#!/usr/bin/env python3
"""Order of languages in weights against cache (rows В1, Г2) without every pair of languages, with and without TinyLlama. Description, after the data; the verdicts on seven languages stay.
bits_nbsp_check.py was not opened. Usage: recount_drop_two.py"""
import csv, io, itertools, json, numpy as np, recount_support as S
from recount_bits import git
B, CO = "origin/claude/2026-12-22-bits", "origin/claude/2026-12-19-colab"; G = list(S.LANGS); K = list(S.LANGS.values()); M = S.load(B); WT, X = {}, {}
def rows(ref, f): return csv.DictReader(io.StringIO(git("show", f"{ref}:{f}")))
for f in git("ls-tree", "-r", "--name-only", CO, "results/2026-12-22_req/core_3").split():
    if not f.endswith(".csv"): continue
    m = S.norm(json.loads(git("show", f"{CO}:{f.rsplit('/', 1)[0]}/meta.json"))["repo"])
    for r in rows(CO, f):
        if r["scheme"][0] == "w": WT.setdefault(m, dict(T={}))["T"].setdefault(("ntrex", r["lang"], int(r["scheme"][1:])), np.full((32, 2), np.nan))[int(r["window"])] = float(r["n"]), float(r["kl_sum"])
D = "results/2026-12-22_support/gguf"
for d in sorted({f.rsplit("/", 1)[0] for f in git("ls-tree", "-r", "--name-only", B, D).split() if f.endswith(".csv")}):
    if "failed" in d or not d.endswith(".cuda"): continue
    j = json.loads(git("show", f"{B}:{d}/meta.json")); m = S.norm(j.get("repo") or j["model"])
    for l in ["eng", *K]:
        for r in rows(B, f"{d}/ntrexgguf_{l}.csv"):
            if r["scheme"] == "Q4_K_M": X.setdefault((m, l), np.full((32, 2), np.nan))[int(r["window"])] = float(r["n"]), float(r["kl_sum"])
ms = sorted(WT); assert len(ms) == 6 and {m for m, _ in X} == set(ms) and all(np.isfinite(v).all() for v in X.values())
rng = np.random.default_rng(0); N = 4000; W = np.vstack([np.ones(32), rng.multinomial(32, np.ones(32) / 32, N)]); kl = lambda m, l: (W @ X[m, l][:, 1]) / (W @ X[m, l][:, 0])
c = np.stack([np.stack([S.bits(M[m], "ntrex", k, W) for k in K], 1) for m in ms]); Z = {"grid": np.stack([np.stack([S.bits(WT[m], "ntrex", k, W) for k in K], 1) for m in ms]), "Q4_K_M": np.stack([np.clip(np.stack([.5 * np.log2(kl(m, k) / kl(m, "eng")) for k in K], 1), -1, 2) for m in ms])}
C = lambda a: a - a.mean(-1, keepdims=True); cor = lambda a, b: (C(a) * C(b)).sum(-1) / np.sqrt((C(a) ** 2).sum(-1) * (C(b) ** 2).sum(-1))
def show(z, keep, who):
    r = cor(z[who][:, :, keep], c[who][:, :, keep]); pk = np.random.default_rng(1).integers(0, len(who), (len(who), N)); b = np.take_along_axis(r[:, 1:], pk, 0).mean(0); return r[:, 0], r[:, 0].mean(), *np.percentile(b, [2.5, 97.5])
f = lambda s: f"{s[1]:+.2f} [{s[2]:+.2f}, {s[3]:+.2f}]"; al = list(range(6)); nt = [i for i, m in enumerate(ms) if "tinyllama" not in m]; print("bits", git("rev-parse", "--short", B).strip(), "models", [m[:9] for m in ms])
for n, z in Z.items():
    print(f"== {n} against cache; six models | five without TinyLlama | by model"); L = []
    for p in [(), *itertools.combinations(range(7), 2)]:
        k = [i for i in range(7) if i not in p]; a, b = show(z, k, al), show(z, k, nt); t = "-".join(G[i] for i in p) or "all seven"; L.append((a[1], b[1], b[2])); print(f"  without {t:9s} {f(a)} | {f(b)} |", " ".join(f"{v:+.2f}" for v in a[0]))
    q = np.array(L[1:]); print(f"  over 21 pairs: six models, mean r from {q[:, 0].min():+.2f} to {q[:, 0].max():+.2f}; without TinyLlama from {q[:, 1].min():+.2f} to {q[:, 1].max():+.2f}, smallest lower limit {q[:, 2].min():+.2f}")
