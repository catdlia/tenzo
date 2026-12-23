#!/usr/bin/env python3
"""Pooled numbers of the short paper from committed files (paper/data/*.csv, results/paper/recount_*.json): mean of seven languages, equal weight per family, bootstrap over families."""
import csv, json, pathlib, numpy as np
P = pathlib.Path(__file__).resolve().parents[1]; R = [r for r in csv.DictReader(open(P / "paper/data/fig_surcharge.csv"))]
M = [r for r in R if r["kind"] == "model"]; ms = sorted({r["name"] for r in M}); fam = {r["name"]: r["family"] for r in M}; U = sorted(set(fam.values())); L = ("DE", "CS", "PL", "BG", "UK", "TR", "EL")
ix = np.random.default_rng(0).integers(0, len(U), (20000, len(U)))
def pool(k, ls, sub=None):
    v = {m: np.mean([float(r[k]) for r in M if r["name"] == m and r["lang"] in ls]) for m in ms}; f = np.array([np.mean([v[m] for m in ms if fam[m] == u]) for u in U]); return f
def show(nm, f): print(f"{nm}: {f.mean():+.3f} [{np.percentile(f[ix].mean(1), 2.5):+.3f}, {np.percentile(f[ix].mean(1), 97.5):+.3f}]")
print(R[0]["source"], "|", len(ms), "models", len(U), "families")
for k in ("total", "tokens", "rest", "per_token"):
    show(f"{k:9s} seven languages", pool(k, L)); show(f"{k:9s} UK", pool(k, ("UK",))); x = [float(r[k]) for r in M]; print(f"   cells below zero {sum(v < 0 for v in x)} of {len(x)}")
S4 = ("CS", "PL", "BG", "UK")
for k in ("total", "rest"): show(f"{k} Slavic minus TR", pool(k, S4) - pool(k, ("TR",))); show(f"{k} Slavic minus DE", pool(k, S4) - pool(k, ("DE",)))
z = {(r["measure"], r["lang"]): float(r["kl_ratio"]) for r in csv.DictReader(open(P / "paper/data/fig_kl_bits.csv")) if r["levels"] == "16"}
for q in ("text", "token"): print(f"KL at 16 levels against English, {q}: UK x{z[q, 'UK']:.2f}, geometric mean of seven x{np.exp(np.mean([np.log(z[q, l]) for l in L])):.2f}")
for c, n in (("NTREX", "recount_support"), ("WMT24++", "recount_support_wmt24pp")):
    d = json.load(open(P / f"results/paper/{n}.json"))["D2"]; f = lambda a, b: f"{d[a]:+.3f} pairs [{d[b + '_pairs'][0]:+.3f}, {d[b + '_pairs'][1]:+.3f}] families [{d[b + '_families'][0]:+.3f}, {d[b + '_families'][1]:+.3f}]"
    print(f"D2 {c}: {len(d['pairs'])} pairs, {len(d['base_families'])} base families, verdict {d['verdict']}; difference of differences {f('did', 'did_ci')}; fall {f('drop', 'drop_ci')}")
    print("   fall by pair", {k.split('/')[-1]: round(v["drop"], 3) for k, v in d["pairs"].items()})
from scipy.stats import t as T
print("each language: mean, family 95 % interval, t interval, bootstrap interval corrected for seven languages (99.3 %)")
for k in ("total", "rest", "per_token"):
    for l in L:
        f = pool(k, (l,)); b = f[ix].mean(1); h = T.ppf(.975, len(U) - 1) * f.std(ddof=1) / len(U) ** .5; q = np.percentile(b, [2.5, 97.5, 100 * .025 / 7, 100 - 100 * .025 / 7])
        print(f"  {k:9s} {l} {f.mean():+.3f} [{q[0]:+.3f}, {q[1]:+.3f}] t [{f.mean() - h:+.3f}, {f.mean() + h:+.3f}] corrected [{q[2]:+.3f}, {q[3]:+.3f}] models below zero {sum(float(r[k]) < 0 for r in M if r['lang'] == l)} of {len(ms)}")
f = pool("per_token", L); print("per token by family", {u: round(float(v), 2) for u, v in zip(U, f)}, "| below 0.1:", int((f < .1).sum()), "of", len(U))
def low(k, ls, keep): g = pool(k, ls)[keep]; i = np.random.default_rng(1).integers(0, len(g), (4000, len(g))); return np.percentile(g[i].mean(1), 2.5)
for k in ("per_token", "rest"):
    w = [(low(k, tuple(x for x in L if x != l), np.array([u != o for u in U])), l, o) for l in L for o in U]; print(f"{k}: smallest lower limit without one language and one family {min(w)[0]:+.3f} (without {min(w)[1]}, {min(w)[2]}), above zero in {sum(x[0] > 0 for x in w)} of {len(w)}")
