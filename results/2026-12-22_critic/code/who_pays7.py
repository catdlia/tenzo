"""Who pays, third pair against the Mistral base, cache and weights, BOTH units: surcharge against English of the same model (bits by crossing) and half log2 of KL per token, no English. NTREX. Description. -> ../who_pays7.json"""
import csv, io, json
import numpy as np
import crit as K
from secondref_io import git_show as g
C = K.draws(10000); R = {}; ci = lambda v: [round(float(x), 3) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]; BIG = "origin/claude/2026-12-23-big:results/2026-12-23_big/"
def put(S, l, x, w, n, k): S.setdefault((l, x), np.full((32, 2), np.nan))[int(w)] = float(n), float(k)
def cache(m):
    S = {}
    if m == "mistral-7b":
        for l in ("eng", *K.LANGS):
            for r in csv.DictReader(io.StringIO(g(f"origin/claude/2026-12-19-colab:results/2026-12-22_bits_colab/bits/{m}.legacy32/ntrex_{l}.csv"))):
                if r["scheme"][0] == "u" and r["scheme"][1:].isdigit(): put(S, l, int(r["scheme"][1:]), r["window"], r["n"], r["kl_sum"])
    else:
        for r in csv.DictReader(io.StringIO(g(f"{BIG}data_7b/{m}.legacy32/windows.csv"))):
            if r["corpus"] == "ntrex" and r["variant"] == "a" and not r["partner"] and r["scheme"][0] == "u": put(S, r["lang"], int(r["scheme"][1:]), r["window"], r["n"], r["kl"])
    return S
def weights(m):
    S = {}
    for l in ("eng", "pol", "deu", "ukr"):
        for r in csv.DictReader(io.StringIO(g(f"{BIG}wq_7b/{m}.legacy32/ntrexwq_{l}.csv"))):
            if r["scheme"][0] == "w": put(S, l, int(r["scheme"][1:]), r["window"], r["n"], r["kl_sum"])
    return S
for nm, f in (("cache", cache), ("weights", weights)):
    B, P, G = f("mistral-7b"), f("bielik-7b"), f("leolm-7b"); assert all(np.array_equal(B[l, 16][:, 0], X[l, 16][:, 0]) for X in (P, G) for l in ("eng", "pol", "deu", "ukr"))
    lk = lambda S, l, x=16: np.log((C @ S[l, x][:, 1]) / (C @ S[l, x][:, 0])); gr = lambda S, l: [x for x in K.GRID if (l, x) in S]
    U = {"surcharge against English": lambda S, l: K.crossing(np.log2(gr(S, l)), np.stack([lk(S, l, x) for x in gr(S, l)], -1), lk(S, "eng"))[0] - 4, "half log2 KL, no English": lambda S, l: lk(S, l) / (2 * np.log(2))}
    for u, d in U.items():
        own = (d(B, "pol") - d(P, "pol") + d(B, "deu") - d(G, "deu")) / 2; rise = (d(G, "pol") - d(B, "pol") + d(P, "deu") - d(B, "deu")) / 2
        R[f"{nm} | {u}"] = dict(own_fall=ci(own), rise_in_sibling=ci(rise), whole=ci(own + rise), share_own=ci(own / (own + rise)), pol_fall=ci(d(B, "pol") - d(P, "pol")), deu_fall=ci(d(B, "deu") - d(G, "deu")), ukr_rise_bielik=ci(d(P, "ukr") - d(B, "ukr")), ukr_rise_leolm=ci(d(G, "ukr") - d(B, "ukr")))
    R[f"{nm} | KL over base at 16"] = {m: {l: round(float(np.exp(lk(S, l)[0] - lk(B, l)[0])), 2) for l in ("eng", "pol", "deu", "ukr")} for m, S in (("bielik", P), ("leolm", G))}
(K.HERE / "who_pays7.json").write_text(json.dumps(R, indent=1)); [print(k, json.dumps(v)) for k, v in R.items()]
