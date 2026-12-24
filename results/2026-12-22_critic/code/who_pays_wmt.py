"""Who pays on WMT24++, cache, both units. -> ../who_pays_wmt.json"""
import csv, io, json
import numpy as np
import crit as K
from secondref_io import git_show as g
BIG = "origin/claude/2026-12-23-big:results/2026-12-23_big/"; COL = "origin/claude/2026-12-19-colab:results/2026-12-22_bits_colab/bits/"; C = K.draws(10000); R = {}; ci = lambda v: [round(float(x), 3) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]
def put(S, l, x, w, n, k): S.setdefault((l, x), np.full((32, 2), np.nan))[int(w)] = float(n), float(k)
def load(m, d, langs):
    S = {}
    if m == "mistral-7b":
        for l in langs:
            for r in csv.DictReader(io.StringIO(g(f"{COL}{m}.legacy32/wmt24pp_{l}.csv"))):
                if r["scheme"][0] == "u" and r["scheme"][1:].isdigit(): put(S, l, int(r["scheme"][1:]), r["window"], r["n"], r["kl_sum"])
    else:
        for r in csv.DictReader(io.StringIO(g(f"{BIG}{d}/{m}.legacy32/windows.csv"))):
            if r["corpus"] == "wmt24pp" and r["variant"] == "a" and not r["partner"] and r["scheme"][0] == "u" and r["lang"] in langs: put(S, r["lang"], int(r["scheme"][1:]), r["window"], r["n"], r["kl"])
    return S
for t, (b, p, q, x, y, d) in {"9b": ("gemma-2-9b-it", "mamaylm-9b", "bggpt-9b", "ukr", "bul", "data_9b"), "7b": ("mistral-7b", "bielik-7b", "leolm-7b", "pol", "deu", "data_7b")}.items():
    B, P, G = (load(m, d, ("eng", x, y)) for m in (b, p, q)); lk = lambda S, l, L=16: np.log((C @ S[l, L][:, 1]) / (C @ S[l, L][:, 0])); gr = lambda S, l: [L for L in K.GRID if (l, L) in S]
    for u, f in {"without English": lambda S, l: lk(S, l) / (2 * np.log(2)), "against English": lambda S, l: K.crossing(np.log2(gr(S, l)), np.stack([lk(S, l, L) for L in gr(S, l)], -1), lk(S, "eng"))[0] - 4}.items():
        own = (f(B, x) - f(P, x) + f(B, y) - f(G, y)) / 2; rise = (f(G, x) - f(B, x) + f(P, y) - f(B, y)) / 2; R[f"{t} {u}"] = dict(own=ci(own), rise=ci(rise), share=ci(own / (own + rise)))
(K.HERE / "who_pays_wmt.json").write_text(json.dumps(R, indent=1)); [print(k, json.dumps(v)) for k, v in R.items()]
