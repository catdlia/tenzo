#!/usr/bin/env python3
"""Second count of V1-V4 of results/2026-12-23_big with none of the code of big_analyze.py, bits_support.py or bits_analyze.py: python scripts/big_recount.py RAW_BITS RAW_DIAG
Sums straight from the CSV files of the runs, numpy interp for delta, demeaning instead of dummies, own bootstrap with another seed; NTREX character counts from ids_meta.json."""
import csv
import itertools
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
bits, diag = map(pathlib.Path, sys.argv[1:3])
SIX = ["falcon3-10b", "gemma-3-12b-pt", "nemo-12b", "olmo-2-13b", "phi-4-14b", "qwen3-14b"]
PAIR = [("falcon3-3b", "falcon3-10b"), ("gemma-3-4b-pt", "gemma-3-12b-pt"), ("olmo-2-1b", "olmo-2-13b"), ("qwen3-1.7b", "qwen3-14b")]
LG = ["bul", "ces", "deu", "ell", "pol", "tur", "ukr"]
LV = [64, 32, 23, 16, 11, 8]
chars = json.loads((ROOT / "results/2026-12-22_support/ids_meta.json").read_text())["chars"]["ntrex"]


def read(d):
    t = {}
    for x in ["eng", *LG]:
        k, n, l = np.zeros((6, 32)), np.zeros(32), np.zeros(32)
        for r in csv.DictReader(open(d / f"ntrex_{x}.csv")):
            w = int(r["window"])
            if r["scheme"][0] == "u":
                k[LV.index(int(r["scheme"][1:])), w] = float(r["kl_sum"])
                n[w], l[w] = int(r["n"]), -float(r["lp_fp_sum"])
        t[x] = k, n, l
    return t


def delta(t, w):
    c = lambda x: np.log((t[x][0] * w).sum(1) / (t[x][1] * w).sum())
    e = c("eng")[3]
    out = []
    for x in LG:
        y, b = c(x), np.log2(LV)                    # KL grows along LV
        assert np.all(np.diff(y) > 0)
        if y[0] <= e <= y[-1]:
            v = np.interp(e, y, b)
        else:
            i = 0 if e < y[0] else -2
            v = b[i] + (e - y[i]) * (b[i + 1] - b[i]) / (y[i + 1] - y[i])
        out.append(np.clip(v - 4, -1, 2))
    return np.array(out)


T = {m: read(bits / f"{m}.legacy32") for m in SIX} | {s: read(diag / f"{s}.legacy32") for s, _ in PAIR}
one = np.ones(32)
D = {m: delta(T[m], one) for m in T}
rel = lambda m, i: np.array([np.log(T[m][x][i].sum() / sum(chars[x])) - np.log(T[m]["eng"][i].sum() / sum(chars["eng"])) for x in LG])
N, K = {m: rel(m, 2) for m in T}, {m: rel(m, 1) for m in T}
c = lambda v: v - v.mean()


def fit(ms, Dm, lang=False):
    y = np.stack([c(Dm[m]) for m in ms]); X = [np.stack([c(q[m]) for m in ms]) for q in (N, K)]
    if lang:                                        # constants of the languages: subtract the mean over models of every language
        y, X = y - y.mean(0), [q - q.mean(0) for q in X]
    A = np.stack([q.ravel() for q in X], 1)
    return np.linalg.solve(A.T @ A, A.T @ y.ravel())


rng = np.random.default_rng(20261223)
W = rng.multinomial(32, np.full(32, 1 / 32), 1000)
DB = {m: np.stack([delta(T[m], w) for w in W]) for m in SIX}
ci = lambda v: tuple(np.round(np.nanpercentile(v, [2.5, 97.5]), 3))
b1, b2, lev = [], [], []
for i in range(1000):
    s = rng.choice(SIX, 6)
    if len(set(s)) < 2:
        continue
    d = {m: DB[m][i] for m in SIX}
    b1.append(fit(s, d)[0]); lev.append(np.mean([d[m].mean() for m in s]))
    if len(set(s)) > 2:
        b2.append(fit(s, d, True)[0])
print("V1 NLL %.3f" % fit(SIX, D)[0], ci(b1), "tokens %.3f" % fit(SIX, D)[1], "| with languages %.3f" % fit(SIX, D, True)[0], ci(b2), "| without each:", {m: round(float(fit([q for q in SIX if q != m], D)[0]), 3) for m in SIX})
l6 = np.array([D[m].mean() for m in SIX])
print("V2 mean %.3f, t interval +-%.3f, bootstrap" % (l6.mean(), 2.5706 * l6.std(ddof=1) / 6 ** .5), ci(lev), dict(zip(SIX, l6.round(3))))
g = np.array([D[b].mean() - D[s].mean() for s, b in PAIR])
print("V3 level %.3f +- %.3f" % (g.mean(), 3.1824 * g.std(ddof=1) / 2), dict(zip([b for _, b in PAIR], g.round(3))))
res = lambda v, t: v - t * (v @ t) / (t @ t)
tk = np.concatenate([c(K[b]) for _, b in PAIR])
x = res(np.concatenate([c(N[b] - N[s]) for s, b in PAIR]), tk).reshape(4, 7)
y = res(np.concatenate([c(D[b] - D[s]) for s, b in PAIR]), tk).reshape(4, 7)
st = (x * y).sum()
print("V4 beta %.3f p %.4f" % (st / (x * x).sum(), np.mean([(x * y[:, list(p)]).sum() >= st - 1e-12 for p in itertools.permutations(range(7))])))
