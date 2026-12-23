"""F-T15 recounted: is a plan from a mixture of languages as good as the own-language plan? python mix.py FIX_RESULTS_DIR L4_DIR -> ../mix.json
a) window sums; b) plans re-chosen with own exact DP; c) surrogate from single-layer sensitivities only: mixtures WITHOUT any Slavic language (Llama, EuroLLM; German also Qwen3)."""
import csv, json, pathlib, sys
import numpy as np
from scipy.stats import t
F, L4 = map(pathlib.Path, sys.argv[1:3]); O = pathlib.Path(__file__).resolve().parent.parent; SL = ["ukr", "pol", "ces", "bul"]; FI = ["eng", *SL]
LV = [2, 4, 8, 16, 32, 64, 256]; BIT = [2, 3, 4, 5, 6, 7, 9]; R = {}
MS = sorted(p.parent.name for p in F.glob("data/*/mix.json"))
def ti(v): h = t.ppf(.975, len(v) - 1) * np.std(v, ddof=1) / len(v) ** .5; return [round(float(np.mean(v) + s * h), 3) for s in (0, -1, 1)]
for co in ("ntrex", "flores"):
    M = {}
    for m in MS:
        o = {}
        for l in SL:
            k = {}
            for z in csv.DictReader(open(F / f"data/{m}/mix_{co}_{l}.csv")): a = k.setdefault(z["scheme"], [0, 0, 0]); a[0] += float(z["kl_sum"]); a[1] += float(z["n"]); a[2] += 1
            assert len({(a[1], a[2]) for a in k.values()}) == 1; o[l] = {s: np.log(a[0] / a[1]) for s, a in k.items()}
        M[m] = o
    d = lambda a, b, ls=SL: [np.mean([M[m][l][a + "@5"] - M[m][l][b + "@5"] for l in ls]) for m in MS]
    R[co] = {f"{a}-{b}": dict(models=np.round(d(a, b), 3).tolist(), mean_t=ti(d(a, b)), by_language={l: ti(d(a, b, [l])) for l in SL}) for a, b in (("Nq", "E"), ("Nq", "Xq"), ("Mq", "E"), ("Mq", "Xq"), ("Xq", "E"), ("N", "Nq"))}
def sens(m, ls):
    D = L4 / m if (L4 / m / "sens_ntrex_eng.csv").exists() else F / "data" / m; T = {}
    for l in ls:
        k = {}
        for z in csv.DictReader(open(D / f"sens_ntrex_{l}.csv")): k[z["scheme"], int(z["window"])] = (float(z["kl_sum_eq"]), float(z["n_eq"]))
        n = 1 + max(int(s[1:].split(":")[0]) for s, _ in k); T[l] = np.array([[[k[f"{c}{i}:{L}", w] for w in range(16)] for L in (2, 4, 8, 16, 64)] for c in "KV" for i in range(n)])
    return T
def table(T, pick):          # pick: list of (language, window)
    s = sum(T[l][:, :, w] for l, w in pick); v = np.log(np.maximum(s[..., 0] / s[..., 1], 1e-30)); x = np.log([1, 3, 7, 15, 63])
    l32 = v[:, 3] + (v[:, 4] - v[:, 3]) * (np.log(31) - x[3]) / (x[4] - x[3]); return np.minimum.accumulate(np.exp(np.stack([v[:, 0], v[:, 1], v[:, 2], v[:, 3], l32, v[:, 4], v[:, 4] - 2 * (np.log(255) - x[4])], 1)), 1)
def dp(c):
    B = 5 * len(c); best = np.full(B + 1, np.inf); best[0] = 0; ch = []
    for r in c:
        u = np.full((7, B + 1), np.inf)
        for j, b in enumerate(BIT): u[j, b:] = best[:B + 1 - b] + r[j]
        ch.append(u.argmin(0)); best = u.min(0)
    b = int(best.argmin()); p = []
    for h in ch[::-1]: j = int(h[b]); p.append(j); b -= BIT[j]
    return p[::-1]
cost = lambda c, p: float(c[np.arange(len(c)), p].sum()); R["plans_reproduced"] = {}
for m in MS:
    T = sens(m, FI); J = json.load(open(F / f"data/{m}/mix.json")); vec = lambda P: [LV.index(x) for x in P["K"] + P["V"]]; q = {}
    for l in SL:
        rest = [y for y in FI if y != l]
        for nm, pk, P in (("Xq", [(l, w) for w in range(16)], J[l]["Xq@5"]), ("Nq", [(rest[w % 4], w) for w in range(16)], J[l]["Nq@5"])): c = table(T, pk); q[f"{l}:{nm}"] = round(cost(c, vec(P)) / cost(c, dp(c)) - 1, 6)
    c = table(T, [("eng", w) for w in range(16)]); q["E"] = round(cost(c, vec(J["*"]["E@5"])) / cost(c, dp(c)) - 1, 6); R["plans_reproduced"][m] = max(abs(v) for v in q.values())
R["surrogate_8_8"] = {}; rng = np.random.default_rng(4)
for m, ns in (("llama-3.2-1b", ["deu", "tur", "ell"]), ("eurollm-1.7b", ["deu", "tur", "ell"]), ("qwen3-1.7b", ["deu"])):
    T = sens(m, [*FI, *ns]); acc = {}
    for _ in range(100):
        p = rng.permutation(16); A, B = p[:8], p[8:]
        mixp = lambda ls: dp(table(T, [(ls[i % len(ls)], w) for i, w in enumerate(A)])); base = {"eng": mixp(["eng"]), "no Slavic: eng+" + "+".join(ns): mixp(["eng", *ns]), "no Slavic, no eng: " + "+".join(ns): mixp(ns), **{f"only {x}": mixp([x]) for x in ns}}
        for l in SL:
            te = table(T, [(l, w) for w in B]); own = np.log(cost(te, mixp([l]))); pl = {**base, "eng + other Slavic": mixp([y for y in FI if y != l]), "other Slavic only": mixp([y for y in SL if y != l])}
            for k, v in pl.items(): acc.setdefault(k, {}).setdefault(l, []).append(np.log(cost(te, v)) - own)
    R["surrogate_8_8"][m] = {k: dict(mean=round(float(np.mean([np.mean(x) for x in v.values()])), 3), **{l: round(float(np.mean(x)), 3) for l, x in v.items()}) for k, v in acc.items()}
(O / "mix.json").write_text(json.dumps(R, indent=1)); print(MS)
for c in ("ntrex", "flores"): [print(c, k, json.dumps(v)) for k, v in R[c].items()]
print(R["plans_reproduced"]); [print(m, *(f"\n   {k}: {v}" for k, v in o.items())) for m, o in R["surrogate_8_8"].items()]
