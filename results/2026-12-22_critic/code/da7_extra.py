"""Rows G7-G9, table 1 and the fragility of r(Q4_K_M, cache). python da7_extra.py GGUF_DIR DA6_DIR -> ../da7_extra.json"""
import csv, json, pathlib, sys
import numpy as np
import da7 as A, crit as K, variants as V
from da7 import MS, LG, AL, Q, C, T, corr, half, per
NB = len(C); S = {m: A.read(m) for m in MS}; g = np.random.default_rng(8); O = {}; D6 = pathlib.Path(sys.argv[2]) / "results/2026-12-22_support"; r2 = lambda v: [round(float(x), 2) for x in v]; r3 = lambda v: [round(float(x), 3) for x in v]
def old(part, m, sch):
    o = {}
    for l in AL: o[l] = np.array(sorted([float(r[k]) for k in ("window", "n", "kl_sum")] for r in csv.DictReader(open(next((D6 / part).glob(m + ".*")) / f"ntrex{part}_{l}.csv")) if r["scheme"] == sch))[:, 1:]
    return o
def geo(f):                       # f(model, lang) -> [window sums]; ratio on the same text, geometric mean of seven languages, bootstrap over models
    t = np.array([[np.log(f(m, l).sum() / f(m, "eng").sum()) for l in LG] for m in MS]); x = t.mean(1); b = x[g.integers(0, 6, (20000, 6))].mean(1); return dict(all=r2(np.exp([x.mean(), *np.percentile(b, [2.5, 97.5])])), UK=round(float(np.exp(t[:, LG.index("ukr")].mean())), 2), below_one=int((t < 0).sum()), by_model=dict(zip(MS, r2(np.exp(x)))))
W = {m: old("wq", m, "w16") for m in MS}; O["tokens"] = geo(lambda m, l: T[m]["a", l, "", "u16"]["n"]); O["cache u16"] = geo(lambda m, l: T[m]["a", l, "", "u16"]["kl"]); O["weights w16"] = geo(lambda m, l: W[m][l][:, 1])
for q in Q: O[q] = geo(lambda m, l: S[m][l, q][:, 1])
D = np.stack([np.stack([half(per(S[m][l, "Q4_K_M"]), per(S[m]["eng", "Q4_K_M"])) for l in LG]) for m in MS]); Kc = V.delta(T, MS, C)[0]
def fam(r, keep=range(6)): k = list(keep); p = g.integers(0, len(k), (NB - 1, len(k))); return r3([r[k, 0].mean(), *np.percentile(r[k][p, np.arange(1, NB)[:, None]].mean(1), [2.5, 97.5])])
r = corr(D, Kc); O["r"] = fam(r); O["r without model"] = {m: fam(r, [j for j in range(6) if j != i]) for i, m in enumerate(MS)}
O["r without language"] = {l: fam(corr(np.delete(D, j, 1), np.delete(Kc, j, 1))) for j, l in enumerate(LG)}
O["r of Q4_K_M with weights w16"] = r3(corr(D, np.stack([np.stack([half(per(W[m][l]), per(W[m]["eng"])) for l in LG]) for m in MS]))[:, 0])
lv = {m: next((x for x in ("iso0.0064",)), None) for m in MS}; I = {}
for m in MS:                      # equal relative noise on the last state (iso), the level nearest to the cache for English
    names = {r["scheme"] for r in csv.DictReader(open(next((D6 / "iso").glob(m + ".*")) / "ntrexiso_eng.csv")) if r["scheme"].startswith("iso")}; e = T[m]["a", "eng", "", "u16"]; t = np.log(e["kl"].sum() / e["n"].sum()); I[m] = min((old("iso", m, s) for s in sorted(names)), key=lambda o: abs(np.log(o["eng"][:, 1].sum() / o["eng"][:, 0].sum()) - t))
N = np.stack([np.stack([half(per(I[m][l]), per(I[m]["eng"])) for l in LG]) for m in MS]); rn = corr(N, Kc); O["r noise, cache"] = fam(rn); O["G7 r minus r noise"] = fam(r - rn)
(K.HERE / "da7_extra.json").write_text(json.dumps(O, indent=1)); [print(k, json.dumps(v)) for k, v in O.items()]
