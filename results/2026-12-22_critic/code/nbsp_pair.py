"""Third sibling pair on window subsets, and without the English anchor. Description, after the data. -> ../nbsp_pair.json"""
import csv, io, json
import numpy as np
import crit as K
from secondref_io import git_show as g
SRC = "origin/claude/2026-12-23-big:results/2026-12-23_big/"; R = {}; ci = lambda v: [round(float(x), 3) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]
PAIR = {"4b": ("mamaylm-4b", "bggpt-4b", "ukr", "bul", "origin/claude/2026-12-22-bits:results/2026-12-22_support/data"), "9b": ("mamaylm-9b", "bggpt-9b", "ukr", "bul", SRC + "data_9b"), "7b": ("bielik-7b", "leolm-7b", "pol", "deu", SRC + "data_7b")}
def load(src, m):
    S = {}
    for r in csv.DictReader(io.StringIO(g(f"{src}/{m}.legacy32/windows.csv"))):
        if r["variant"] == "a" and not r["partner"] and r["scheme"][0] == "u": S.setdefault((r["corpus"], r["lang"], int(r["scheme"][1:])), np.full((32, 3), np.nan))[int(r["window"])] = float(r["n"]), float(r["kl"]), float(r["nfp"])
    return S
def draws(w):
    rng = np.random.default_rng(11); C = np.zeros((10001, 32)); C[0, w] = 1; np.add.at(C, (np.repeat(np.arange(1, 10001), len(w)), rng.choice(w, (10000, len(w))).ravel()), 1); return C
def delta(S, c, l, W): G = [x for x in K.GRID if (c, l, x) in S]; f = lambda a, x: np.log((W @ S[c, a, x][:, 1]) / (W @ S[c, a, x][:, 0])); return K.crossing(np.log2(G), np.stack([f(l, x) for x in G], -1), f("eng", 16))[0] - 4
W = {"all": np.arange(32), "0-22": np.arange(23), "23-31": np.arange(23, 32)}
for t, (p, q, lp, lq, src) in PAIR.items():
    A, B = load(src, p), load(src, q)
    for c in ("ntrex", "wmt24pp"):
        for w in (W if t == "7b" and c == "ntrex" else ("all",)):
            C = draws(W[w]); U, V = delta(B, c, lp, C) - delta(A, c, lp, C), delta(A, c, lq, C) - delta(B, c, lq, C); h = lambda S, l: .5 * np.log2((C @ S[c, l, 16][:, 1]) / (C @ S[c, l, 16][:, 0])); u, v = h(B, lp) - h(A, lp), h(A, lq) - h(B, lq)
            R[f"{t} {c} windows {w}"] = {"with English": [ci(U), ci(V), ci((U + V) / 2)], "without English": [ci(u), ci(v), ci((u + v) / 2)]}
    if t == "7b":
        n = lambda S, l, w: S["ntrex", l, 16][W[w], 2].sum(); R["NLL Bielik / LeoLM on NTREX, by windows"] = {l: [round(float(n(A, l, w) / n(B, l, w)), 3) for w in ("0-22", "23-31")] for l in ("eng", *K.LANGS)}
(K.HERE / "nbsp_pair.json").write_text(json.dumps(R, indent=1)); [print(k, v) for k, v in R.items()]
