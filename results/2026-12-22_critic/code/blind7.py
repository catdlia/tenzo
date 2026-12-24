"""Two objections of blind round 7. (1) sibling pairs without the English reference: what a common shift changes. (2) no-break spaces and r of table 2. Description, after the data. -> ../blind7.json"""
import csv, io, itertools, json, subprocess
import numpy as np
import crit as K
from secondref_io import git_show as g
C = K.draws(10000); AL = ("eng", *K.LANGS); R = {}; ci = lambda v: [round(float(x), 3) for x in (v[0], *np.nanpercentile(v[1:], [2.5, 97.5]))]
BIG, SUP, COL = "origin/claude/2026-12-23-big:results/2026-12-23_big/", "origin/claude/2026-12-22-bits:results/2026-12-22_support/", "origin/claude/2026-12-19-colab"
def put(S, k, w, n, x): S.setdefault(k, np.full((32, 2), np.nan))[int(w)] = float(n), float(x)
def cache(src, m):
    S = {}
    for r in csv.DictReader(io.StringIO(g(f"{src}/{m}.legacy32/windows.csv"))):
        if r["variant"] == "a" and not r["partner"] and r["scheme"][0] == "u": put(S, (r["corpus"], r["lang"], int(r["scheme"][1:])), r["window"], r["n"], r["kl"])
    return S
def weights7(m):
    S = {}
    for l in ("eng", "pol", "deu", "ukr", "ces", "tur"):
        for r in csv.DictReader(io.StringIO(g(f"{BIG}wq_7b/{m}.legacy32/ntrexwq_{l}.csv"))):
            if r["scheme"][0] == "w": put(S, ("ntrex", l, int(r["scheme"][1:])), r["window"], r["n"], r["kl_sum"])
    return S
lk = lambda S, c, l, L=16, W=C: np.log((W @ S[c, l, L][:, 1]) / (W @ S[c, l, L][:, 0]))
def bits(S, c, l, W=C): G = [x for x in K.GRID if (c, l, x) in S]; return K.crossing(np.log2(G), np.stack([lk(S, c, l, x, W) for x in G], -1), lk(S, c, "eng", 16, W))[0] - 4
# 1. d = B minus A, half log2 KL per token: below zero = cheaper in B; A was taught p, B was taught q
P7, D4 = ("bielik-7b", "leolm-7b", "pol", "deu"), SUP + "data"
jobs = {"7b cache": (*P7, lambda m: cache(BIG + "data_7b", m), ("ntrex", "wmt24pp")), "7b weights": (*P7, weights7, ("ntrex",)), "9b cache": ("mamaylm-9b", "bggpt-9b", "ukr", "bul", lambda m: cache(BIG + "data_9b", m), ("ntrex", "wmt24pp")), "4b cache": ("mamaylm-4b", "bggpt-4b", "ukr", "bul", lambda m: cache(D4, m), ("ntrex", "wmt24pp"))}
for t, (a, b, p, q, rd, cs) in jobs.items():
    A, B = rd(a), rd(b)
    for c in cs:
        L = [l for l in AL if (c, l, 16) in A and (c, l, 16) in B]; U = [l for l in L if l not in (p, q, "eng")]; d = {l: (lk(B, c, l) - lk(A, c, l)) / (2 * np.log(2)) for l in L}; e = (d[p] - d[q]) / 2; s = np.mean([d[l] for l in U], 0); con = {f"{x}-{y}": abs(d[x] - d[y]) / 2 for x, y in itertools.combinations(["eng", *U], 2)}; big = np.stack(list(con.values())).max(0)
        x = {l: bits(B, c, l) - bits(A, c, l) for l in L[1:]}
        R[f"{t} {c}"] = {"B minus A, no reference": {l: ci(v) for l, v in d.items()}, "cheaper in B": int(sum(v[0] < 0 for v in d.values())), "of them upper < 0": int(sum(np.percentile(v[1:], 97.5) < 0 for v in d.values())), "B minus A, against English": {l: ci(v) for l, v in x.items()},
            "effect": ci(e), "effect after every KL of B is multiplied by 1.74": ci(((d[p] + .4) - (d[q] + .4)) / 2), "effect against English": ci((x[p] - x[q]) / 2), "mean shift of untaught": ci(s), "net of it": {p: ci(d[p] - s), q: ci(s - d[q])}, "largest of untaught contrasts, English included": [max(con, key=lambda k: con[k][0]), ci(big)], "effect minus it": ci(e - big), q + " minus next cheapest in B": {l: ci(d[l] - d[q]) for l in U if d[l][0] < s[0]}}
# 2. r of table 2 on windows with and without no-break spaces
LG = list(K.LANGS); MS = list(K.NEW); T = K.windows(); X = {}; Z = {}; half = lambda S, m, l, W: np.clip(.5 * np.log2(((W @ S[m, l][:, 1]) / (W @ S[m, l][:, 0])) / ((W @ S[m, "eng"][:, 1]) / (W @ S[m, "eng"][:, 0]))), -1, 2)
for m in MS:
    for l in AL:
        for r in csv.DictReader(io.StringIO(g(f"{SUP}gguf/{m}.cuda/ntrexgguf_{l}.csv"))):
            if r["scheme"] == "Q4_K_M": put(X, (m, l), r["window"], r["n"], r["kl_sum"])
def kc(m, W):
    S = {("n", l, int(s[1:])): np.stack([v["n"], v["kl"]], 1) for (a, l, p, s), v in T[m].items() if a == "a" and not p and s[0] == "u" and s[1:].isdigit()}
    return np.stack([bits(S, "n", l, W) for l in LG])
def mats(W): return np.stack([kc(m, W) for m in MS]), np.stack([np.stack([half(X, m, l, W) for l in LG]) for m in MS])
def corr(a, b, keep=range(7)): a, b = a[:, list(keep)], b[:, list(keep)]; a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True); return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
def boot(r): i = np.random.default_rng(5).integers(0, len(r), (r.shape[1] - 1, len(r))); return ci(np.r_[r[:, 0].mean(), r[i, np.arange(1, r.shape[1])[:, None]].mean(1)])
def W_(ix, n=4000): return K.draws(n, keep=ix)
noPC = [i for i, l in enumerate(LG) if l not in ("pol", "ces")]; O = R["r, Q4_K_M against cache"] = {}; M = {}
for nm, ix in {"all": range(32), "0-22": range(23), "23-31, no Polish spaces": range(23, 32), "26-31, no Polish or Czech spaces": range(26, 32)}.items():
    k, w = M[nm] = mats(W_(ix)); O[nm] = {"seven": boot(corr(k, w)), "by model": dict(zip(MS, corr(k, w)[:, 0].round(2).tolist())), "without Polish and Czech": boot(corr(k, w, noPC))}
rng = np.random.default_rng(8)
for n, nm in ((9, "23-31, no Polish spaces"), (6, "26-31, no Polish or Czech spaces")):      # is a small set of windows by itself lower or higher?
    W = np.zeros((1000, 32)); [W.__setitem__((i, rng.choice(32, n, replace=False)), 1) for i in range(1000)]; k, w = mats(W); r = corr(k, w).mean(0); O[nm]["random sets of the same size, 2.5 50 97.5 %"] = np.nanpercentile(r, [2.5, 50, 97.5]).round(3).tolist()
a, b = M["0-22"], M["23-31, no Polish spaces"]; O["different windows: cache 23-31, weights 0-22 | cache 0-22, weights 23-31"] = [round(float(corr(b[0], a[1])[:, 0].mean()), 3), round(float(corr(a[0], b[1])[:, 0].mean()), 3)]
cl = [i for i in range(7) if i in noPC]
for l in ("pol", "ces"):
    j = LG.index(l); O[f"{l}: excess over five clean languages in 0-22 minus 23-31"] = {n: ci((x[:, j] - x[:, cl].mean(1) - (y[:, j] - y[:, cl].mean(1))).mean(0)) for n, x, y in (("cache", a[0], b[0]), ("Q4_K_M", a[1], b[1]))}
# how much would be needed: add h bits to Polish and to Czech in both measures
k, w = M["all"]; sh = np.array([l in ("pol", "ces") for l in LG], float)[None, :, None]; O["r if h bits are taken off Polish and Czech in both"] = {h: round(float(corr(k - h * sh, w - h * sh)[:, 0].mean()), 3) for h in (0, .05, .1, .2)}
# the same with the weights on our own 16-level grid (r = 0.86 in the paper)
G, REQ = {}, "results/2026-12-22_req/core_3"; key = lambda s: "".join(ch for ch in s.lower().split("/")[-1] if ch.isalnum())
for f in subprocess.run(["git", "ls-tree", "-r", "--full-tree", "--name-only", COL, REQ], capture_output=True, text=True, check=True).stdout.split():
    if not f.endswith(".csv"): continue
    m = [x for x in MS if key(x) in key(f.split("/")[-2]) or key(x) in key(f.replace("/", ""))]
    for r in csv.DictReader(io.StringIO(g(f"{COL}:{f}"))):
        if m and r["scheme"][0] == "w" and r["scheme"][1:].isdigit(): put(G.setdefault(m[0], {}), ("n", r["lang"], int(r["scheme"][1:])), r["window"], r["n"], r["kl_sum"])
assert sorted(G) == sorted(MS), sorted(G)
O = R["r, weights on our grid against cache"] = {}
for nm, ix in {"all": range(32), "0-22": range(23), "23-31, no Polish spaces": range(23, 32), "26-31, no Polish or Czech spaces": range(26, 32)}.items():
    W = W_(ix); w = np.stack([np.stack([bits(G[m], "n", l, W) for l in LG]) for m in MS]); O[nm] = {"seven": boot(corr(M[nm][0], w)), "without Polish and Czech": boot(corr(M[nm][0], w, noPC))}
(K.HERE / "blind7.json").write_text(json.dumps(R, indent=1))
for k, v in R.items(): print("==", k); [print("  ", a, json.dumps(b)) for a, b in v.items()]
