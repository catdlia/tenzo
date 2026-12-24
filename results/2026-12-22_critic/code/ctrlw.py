"""Control with untaught languages on weights, third pair, NTREX: second count of core's rule (22604d64, b450b596). -> ../ctrlw.json"""
import csv, io, json, itertools
import numpy as np
import crit as K
from secondref_io import git_show as g
BIG = "origin/claude/2026-12-23-big:results/2026-12-23_big/"; C = K.draws(10000); L = ("eng", "pol", "deu", "ukr", "ces", "tur"); U = ("ukr", "ces", "tur"); ci = lambda v: [round(float(x), 3) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]; R = {}
S, gate = {}, {}
for m in ("bielik-7b", "leolm-7b"):
    fp = {}
    for r in csv.DictReader(io.StringIO(g(f"{BIG}data_7b/{m}.legacy32/windows.csv"))):
        if r["corpus"] == "ntrex" and r["variant"] == "a" and not r["partner"] and r["scheme"] == "u16": fp[r["lang"], int(r["window"])] = float(r["nfp"]), float(r["n"])
    dif = 0
    for l in L:
        for r in csv.DictReader(io.StringIO(g(f"{BIG}wq_7b/{m}.legacy32/ntrexwq_{l}.csv"))):
            if r["scheme"][0] == "w":
                w = int(r["window"]); S.setdefault((m, l, int(r["scheme"][1:])), np.full((32, 2), np.nan))[w] = float(r["n"]), float(r["kl_sum"]); a, n = fp[l, w]; dif = max(dif, abs(-float(r["lp_fp_sum"]) / a - 1)); assert n == float(r["n"])
    G = [x for x in K.GRID if (m, "eng", x) in S]; gate[m] = dict(max_nll_difference=dif, kl_falls=all(np.all(np.diff([S[m, l, x][:, 1].sum() for x in G]) < 0) for l in L), complete=all(np.isfinite(S[m, l, x]).all() for l in L for x in G))
lk = lambda m, l, x=16: np.log((C @ S[m, l, x][:, 1]) / (C @ S[m, l, x][:, 0]))
units = {"surcharge": lambda m, l: K.crossing(np.log2(G), np.stack([lk(m, l, x) for x in G], -1), lk(m, "eng"))[0] - 4, "without English": lambda m, l: lk(m, l) / (2 * np.log(2))}
R["gates"] = gate
for u, f in units.items():
    d = {l: f("bielik-7b", l) - f("leolm-7b", l) for l in L[1:]}; e = (d["deu"] - d["pol"]) / 2; con = {f"{x}-{y}": abs(d[x] - d[y]) / 2 for x, y in itertools.combinations(U, 2)}; big = np.stack(list(con.values())).max(0); o = R[u] = {"difference Bielik minus LeoLM": {l: ci(v) for l, v in d.items()}, "effect": ci(e), "contrasts": {k: ci(v) for k, v in con.items()}, "effect minus largest contrast": ci(e - big), "spread of untaught, SD": round(float(np.std([d[x][0] for x in U], ddof=1)), 3)}
    for nm, s in {"all": U, **{f"without {x}": [y for y in U if y != x] for x in U}, "only ukr": ["ukr"]}.items(): sh = np.mean([d[x] for x in s], 0); o[f"net of shift, {nm}"] = dict(shift=ci(sh), deu=ci(d["deu"] - sh), pol=ci(sh - d["pol"]))
    sd = o["spread of untaught, SD"]; o["German net if languages, not windows, are the sample: t interval, 2 df"] = [round(float(d["deu"][0] - np.mean([d[x][0] for x in U]) + s * 4.303 * sd / 3 ** .5), 2) for s in (-1, 1)]
(K.HERE / "ctrlw.json").write_text(json.dumps(R, indent=1)); [print(k, *(f"\n   {a}: {json.dumps(b)}" for a, b in v.items())) for k, v in R.items()]
