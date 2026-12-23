#!/usr/bin/env python3
"""Own recount of rule D-A6 (bits, results/2026-12-22_support/PLAN.md, section 11): weights quantized, cache untouched, against the cache compressed. Same delta, languages and windows.
bits_weights.py was not opened. Usage: recount_weights.py [ref of the weight data]"""
import csv, io, json, sys
import numpy as np
import recount_support as S, recount_d6 as R, predict_surcharge as Q
from recount_bits import git
BITS = "origin/claude/2026-12-22-bits"; ref = sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-19-colab"; D0 = "results/2026-12-22_req/core_3"; WT = {}
for f in git("ls-tree", "-r", "--name-only", ref, D0).split():
    if not f.endswith(".csv"): continue
    m = S.norm(json.loads(git("show", f"{ref}:{f.rsplit('/', 1)[0]}/meta.json"))["repo"]); T = {}
    for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{f}"))):
        if r["scheme"][0] == "w": T.setdefault((r["lang"], int(r["scheme"][1:])), {})[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]))
    for (l, L), v in T.items(): assert sorted(v) == list(range(32)); WT.setdefault(m, dict(T={}))["T"]["ntrex", l, L] = np.array([v[w] for w in range(32)])
G = list(S.LANGS); K = list(S.LANGS.values()); M = S.load(BITS); ms = sorted(WT); assert len(ms) == 6 and all(m in M for m in ms); fam = [M[m]["family"] for m in ms]; one = np.ones((1, 32)); rng = np.random.default_rng(0)
print("weights", git("rev-parse", "--short", ref).strip(), "cache", git("rev-parse", "--short", BITS).strip(), len(ms), "models", len(set(fam)), "families")
for m in ms:   # gate: KL falls with L
    for l in ["eng", *K]:
        y = [S.lkl(WT[m], "ntrex", l, L, one)[0] for L in (8, 11, 16, 23, 32, 64)]
        if any(a <= b for a, b in zip(y, y[1:])): print("NOT MONOTONE", m, l)
dl = lambda X, m, W: np.stack([S.bits(X[m], "ntrex", k, W) for k in K], 1); cor = lambda a, b: ((a - a.mean(-1, keepdims=True)) * (b - b.mean(-1, keepdims=True))).sum(-1) / np.sqrt(((a - a.mean(-1, keepdims=True)) ** 2).sum(-1) * ((b - b.mean(-1, keepdims=True)) ** 2).sum(-1))
w = np.array([dl(WT, m, one)[0] for m in ms]); c = np.array([dl(M, m, one)[0] for m in ms]); r = cor(w, c); rank = lambda v: v.argsort(-1).argsort(-1).astype(float); rho = cor(rank(w), rank(c))
W = np.stack([np.bincount(i, minlength=32) for i in rng.integers(0, 32, (4000, 32))]).astype(float); wb = np.stack([dl(WT, m, W) for m in ms]); cb = np.stack([dl(M, m, W) for m in ms]); rb = cor(wb, cb); pick = rng.integers(0, 6, (6, 4000)); q = lambda v: np.percentile(v, [2.5, 97.5])
lo, hi = q(np.take_along_axis(rb, pick, 0).mean(0)); print(f"\n1. order: mean r {r.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]; rank correlation positive in {(rho > 0).sum()} of 6")
B = R.nll(BITS); C = {l: float(np.sum(v)) for l, v in json.loads(git("show", f"{BITS}:results/2026-12-22_support/ids_meta.json"))["chars"]["ntrex"].items()}
X = np.array([[np.log(B[m, "ntrex", k][0] / C[k] / (B[m, "ntrex", "eng"][0] / C["eng"])) for k in K] for m in ms]); T = np.array([[np.log(B[m, "ntrex", k][1] / C[k] / (B[m, "ntrex", "eng"][1] / C["eng"])) for k in K] for m in ms]); R.NB = 2000
fw = R.fit(w, X, T, fam); fc = R.fit(c, X, T, fam); show = lambda f, k: f"{f[k]['coef']:+.2f} [{f[k]['lo']:+.2f}, {f[k]['hi']:+.2f}]"
print("2. slope on ln NLL per character: weights", show(fw, "plain"), "| cache", show(fc, "plain"), "\n   without each family", {k: round(v, 2) for k, v in fw["plain"]["without_family"].items()}, "\n   with language constants: weights", show(fw, "language_constants"), "| cache", show(fc, "language_constants"))
p = fw["plain"]; print("RULE:", "refuted" if hi < .5 or p["hi"] * np.log(2) < .05 else "confirmed" if lo > .5 and (rho > 0).sum() >= 5 and p["lo"] > 0 and all(v > 0 for v in p["without_family"].values()) else "undetermined")
ev = (np.arange(32) % 2 == 0)[None].astype(float); od = 1 - ev; two = np.array([(cor(dl(WT, m, a), dl(M, m, b))[0] + cor(dl(WT, m, b), dl(M, m, a))[0]) / 2 for m in ms for a, b in [(ev, od)]])
print("\nbeside: r on different windows (even / odd)", two.mean().round(3), two.round(2)); z = np.arctanh(r); h = 2.571 * z.std(ddof=1) / 6 ** .5; print(f"beside: r through Fisher z, t interval over models {np.tanh(z.mean()):.3f} [{np.tanh(z.mean() - h):.3f}, {np.tanh(z.mean() + h):.3f}]"); d = lambda v: v - v.mean(1, keepdims=True); res = cor(d(w) - d(w).mean(0), d(c) - d(c).mean(0)); print("beside: r after removing the mean of each language", res.mean().round(3), res.round(2))
oth = np.array([np.mean([cor(w[i], c[j]) for j in range(6) if j != i]) for i in range(6)]); print("beside: weights of one model against the cache of OTHER models", oth.mean().round(3), oth.round(2))
lv = q((w - c).mean(1)[rng.integers(0, 6, (10000, 6))].mean(1)); print(f"level: weights {w.mean():+.3f}, cache {c.mean():+.3f}, difference {(w - c).mean():+.3f} families [{lv[0]:+.3f}, {lv[1]:+.3f}]")
for i, m in enumerate(ms): print(f"  {m[:22]:22s} r {r[i]:+.2f} rank {rho[i]:+.2f} level {w[i].mean():+.2f}/{c[i].mean():+.2f} | weights", " ".join(f"{l} {v:+.2f}" for l, v in zip(G, w[i])), "| cache", " ".join(f"{v:+.2f}" for v in c[i]))
def text_bits(X, m, k):   # bits for the same KL per TEXT (sum over the parallel windows) as English at 16 levels, minus 4
    LV = (8, 11, 16, 23, 32, 64); f = lambda l, L: np.log(X[m]["T"]["ntrex", l, L][:, 1].sum()); y = [f(k, L) for L in LV]; t = f("eng", 16); x = np.log2(LV)
    j = next((i for i in range(5) if y[i] >= t >= y[i + 1]), 4 if t < y[-1] else 0); return x[j] + (y[j] - t) * (x[j + 1] - x[j]) / (y[j] - y[j + 1]) - 4
print("\nsame TEXT, bits, not used for r (both sides share the tokens, r would be inflated)")
for n, Z in (("weights", WT), ("cache", M)):
    V = np.array([[text_bits(Z, m, k) for k in K] for m in ms]); b = q(V.mean(1)[rng.integers(0, 6, (10000, 6))].mean(1)); print(f"  {n:8s} mean {V.mean():+.3f} families [{b[0]:+.3f}, {b[1]:+.3f}]; cells below zero {(V < 0).sum()} of 42 |", " ".join(f"{l} {v:+.2f}" for l, v in zip(G, V.mean(0))))
