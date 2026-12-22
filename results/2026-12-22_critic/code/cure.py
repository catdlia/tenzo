"""C6: gain G of the per-layer plans, recounted from window sums. python cure.py DIR_OF_MODEL -> ../cure_<model>.json, .csv"""
import csv, json, pathlib, sys
import numpy as np
D = pathlib.Path(sys.argv[1]); M = D.name; OUT = pathlib.Path(__file__).parent.parent
PRE = "test" if (D / "plans.json").exists() else "first"  # first_*: budget 5 and five languages only, no plans M, N, S
LG = [a for a in ("eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell") if (D / f"{PRE}_ntrex_{a}.csv").exists()]; X7 = LG[1:]; SL = ["ukr", "pol", "ces", "bul"]
LV = [2, 4, 8, 16, 32, 64, 256]; BIT = np.array([2, 3, 4, 5, 6, 7, 9]); BUD = 5; REP = 4000; rng = np.random.default_rng(0)
def load(f):
    d = {}
    for z in csv.DictReader(open(f)): d.setdefault(z["scheme"], {})[int(z["window"])] = [float(z[c]) for c in ("kl_sum", "n", "kl_sum_eq", "n_eq")]
    return {s: np.array([v[w] for w in sorted(v)]) for s, v in d.items()}
def bits(lk, curve):  # lk (R,), curve (R, 7) of ln KL, decreasing in bits; linear, end segments extended
    c = np.minimum.accumulate(curve, 1); i = np.clip((c > lk[:, None]).sum(1) - 1, 0, 5); r = np.arange(len(lk))
    return BIT[i] + (lk - c[r, i]) / (c[r, i + 1] - c[r, i]) * (BIT[i + 1] - BIT[i])
ci = lambda v: [round(float(v[0]), 4), *[round(float(q), 4) for q in np.nanpercentile(v[1:], [2.5, 97.5])]]
res, rows = {"languages": LG}, []; plans = json.load(open(D / ("plans.json" if PRE == "test" else "first.json")))
for corp in ("ntrex", "flores"):
    if not all((D / f"{PRE}_{corp}_{a}.csv").exists() for a in LG): continue
    T = {l: load(D / f"{PRE}_{corp}_{l}.csv") for l in LG}; n = len(T["eng"]["u16"]); W = np.vstack([np.ones(n), rng.multinomial(n, np.ones(n) / n, REP)])
    l = {a: {s: np.log(W @ v[:, 0] / (W @ v[:, 1])) for s, v in T[a].items()} for a in LG}
    cur = {a: np.stack([l[a][f"u{L}"] for L in LV], 1) for a in LG}; G = {a: {s: bits(v, cur[a]) - BUD for s, v in l[a].items()} for a in LG}
    prem = {a: bits(l["eng"]["u16"], cur[a]) - BUD for a in LG}; o = res[corp] = {"windows": n, "control_uni5": max(abs(G[a]["uni@5"][0]) for a in LG)}
    pl = ["E", "X", "M", "N", "S", "split", "E1", "E2", "X1", "X2", "R0", "R1", "R2"]
    for a in LG:
        for p in pl:
            if p + "@5" in G[a]: rows.append([M, corp, a, p, *ci(G[a][p + "@5"]), *ci(prem[a])])
    g = lambda a, p: G[a][p + "@5"]; L = lambda a, p: l[a][p + "@5"]; av = lambda f, s=X7: np.mean([f(a) for a in s], 0)
    R = lambda a: np.mean([g(a, f"R{i}") for i in range(3)], 0)
    q = {"premium": lambda a: prem[a], "G_E": lambda a: g(a, "E"), "G_X": lambda a: g(a, "X"), "G_split": lambda a: g(a, "split"), "G_R": R,
         "E-premium": lambda a: g(a, "E") - prem[a], "split-premium": lambda a: g(a, "split") - prem[a], "X-split": lambda a: g(a, "X") - g(a, "split"), "E-split": lambda a: g(a, "E") - g(a, "split"),
         "E-R": lambda a: g(a, "E") - R(a), "X-E": lambda a: g(a, "X") - g(a, "E"), "N-E": lambda a: g(a, "N") - g(a, "E"), "X-N": lambda a: g(a, "X") - g(a, "N"), "S-E": lambda a: g(a, "S") - g(a, "E"),
         "A_uni": lambda a: l[a]["uni@5"] - l["eng"]["uni@5"], "A_E": lambda a: L(a, "E") - L("eng", "E"), "A_E-A_uni": lambda a: L(a, "E") - L("eng", "E") - l[a]["uni@5"] + l["eng"]["uni@5"],
         "half_dlnKL": lambda a: (L(a, "E1") + L(a, "E2") - L(a, "X1") - L(a, "X2")) / 2, "half_dG": lambda a: (g(a, "X1") + g(a, "X2") - g(a, "E1") - g(a, "E2")) / 2,
         "half_E-0.8X": lambda a: (g(a, "E1") + g(a, "E2") - .8 * (g(a, "X1") + g(a, "X2"))) / 2, "bits_X": lambda a: g(a, "X") + BUD, "kl_uni": lambda a: np.exp(l[a]["uni@5"]), "slope_4_6": lambda a: (cur[a][:, 2] - cur[a][:, 4]) / 2}
    q = {k: f for k, f in q.items() if "N@5" in G["ukr"] or k not in ("N-E", "X-N", "S-E")}
    for k, f in q.items(): o[k] = {**{a: ci(f(a)) for a in X7}, "mean": ci(av(f)), "slav4": ci(av(f, SL))}
    o["ratio_full"] = {**{a: ci(g(a, "E") / g(a, "X")) for a in X7}, "mean": ci(av(lambda a: g(a, "E")) / av(lambda a: g(a, "X")))}
    hs = lambda a, c: g(a, c + "1") + g(a, c + "2"); o["ratio_half"] = {**{a: ci(hs(a, "E") / hs(a, "X")) for a in X7}, "mean": ci(av(lambda a: hs(a, "E")) / av(lambda a: hs(a, "X")))}
    o["noise_same_language"] = {a: dict(X1_X2=round(float(L(a, "X1")[0] - L(a, "X2")[0]), 4), E1_E2=round(float(L(a, "E1")[0] - L(a, "E2")[0]), 4), both_X_better=bool(max(L(a, "X1")[0], L(a, "X2")[0]) < min(L(a, "E1")[0], L(a, "E2")[0]))) for a in X7}
    o["eng_slope_4_6"], o["eng_G_E"] = ci((cur["eng"][:, 2] - cur["eng"][:, 4]) / 2), ci(g("eng", "E"))
# --- choice of the plan: own exact DP
S = {a: load(D / f"sens_ntrex_{a}.csv") for a in LG}; nl = len(plans["*"]["E@5"]["K"]); EL = [f"{c}{i}" for c in "KV" for i in range(nl)]
TT = {a: np.array([[S[a][f"{e}:{L}"] for L in (2, 4, 8, 16, 64)] for e in EL]) for a in LG}  # element, level, window, field
def table(a, win, eq):
    f = 2 if eq else 0; v = np.log(np.maximum(TT[a][:, :, win, f].sum(2) / TT[a][:, :, win, f + 1].sum(2), 1e-30)); x = np.log(np.array([1, 3, 7, 15, 63]))
    l32 = v[:, 3] + (v[:, 4] - v[:, 3]) * (np.log(31) - x[3]) / (x[4] - x[3]); l256 = v[:, 4] - 2 * (np.log(255) - x[4])
    return np.minimum.accumulate(np.exp(np.stack([v[:, 0], v[:, 1], v[:, 2], v[:, 3], l32, v[:, 4], l256], 1)), 1)
def dp(c):
    B = BUD * len(c); best = np.full(B + 1, np.inf); best[0] = 0; ch = []
    for r in c:
        t = np.full((7, B + 1), np.inf)
        for j, b in enumerate(BIT): t[j, b:] = best[:B + 1 - b] + r[j]
        ch.append(t.argmin(0)); best = t.min(0)
    b = int(best.argmin()); p = []
    for h in ch[::-1]: j = h[b]; p.append(j); b -= BIT[j]
    return np.array(p[::-1])
def split(c):
    k = c[:nl].sum(0)[:, None] + c[nl:].sum(0)[None]; k = np.where(BIT[:, None] + BIT[None] <= 2 * BUD, k, np.inf); return tuple(int(LV[i]) for i in np.unravel_index(k.argmin(), k.shape))
cost = lambda c, p: float(c[np.arange(len(c)), p].sum()); get = lambda a, p: plans["*" if p[0] == "E" else a][p + "@5"]; vec = lambda P: [LV.index(x) for x in P["K"] + P["V"]]
chk = {}; a16, h1, h2 = np.arange(16), np.arange(8), np.arange(8, 16)
for a in LG:
    for p, win, eq in ((("E" if a == "eng" else "X") + s, w, e) for s, w, e in (("", a16, False), ("1", h1, True), ("2", h2, True))):
        c = table(a, win, eq); m, t = dp(c), np.array(vec(get(a, p))); chk[f"{a}:{p}"] = [int((m != t).sum()), round(cost(c, t) / cost(c, m) - 1, 9)]
res["dp_vs_plans_json"] = chk; res["split_pair"] = {a: [sorted(set(plans[a]["split@5"][c])) for c in "KV"] + [split(table(a, a16, False))] for a in LG}
r2 = np.random.default_rng(1); d8, d3, n3 = {a: [] for a in X7}, {a: [] for a in X7}, {a: [] for a in X7}
for _ in range(200):
    p = r2.permutation(16); A, B, (u, v, w) = p[:8], p[8:], (p[:5], p[5:10], p[10:])
    pe, pu, pv = (dp(table("eng", z, True)) for z in (A, u, v))
    for a in X7:
        t = table(a, B, True); d8[a].append(np.log(cost(t, pe) / cost(t, dp(table(a, A, True))))); t = table(a, w, True); xu, xv = (np.log(cost(t, dp(table(a, z, True)))) for z in (u, v))
        d3[a].append((np.log(cost(t, pu)) + np.log(cost(t, pv)) - xu - xv) / 2); n3[a].append(xu - xv)
ps = lambda v: [round(float(np.mean(v)), 4), *[round(float(x), 4) for x in np.percentile(v, [2.5, 97.5])], round(float(np.mean(np.array(v) > 0)), 3)]; al = lambda d: np.mean([d[a] for a in X7], 0)
res["surrogate_8_8_E_minus_X"] = {**{a: ps(d8[a]) for a in X7}, "mean": ps(al(d8))}; res["surrogate_5_5_6_E_minus_X"] = {**{a: ps(d3[a]) for a in X7}, "mean": ps(al(d3))}; res["surrogate_5_5_6_null_X_minus_X"] = {**{a: ps(n3[a]) for a in X7}, "mean": ps(al(n3))}
res["surrogate_real_halves"] = {a: [round(float(np.log(cost(table(a, o, True), vec(get("eng", "E" + i))) / cost(table(a, o, True), vec(get(a, "X" + i))))), 4) for i, o in (("1", h2), ("2", h1))] for a in X7}
json.dump(res, open(OUT / f"cure_{M}.json", "w"), indent=1, ensure_ascii=False)
w = csv.writer(open(OUT / f"cure_{M}.csv", "w")); w.writerow("model corpus lang plan G lo hi premium prem_lo prem_hi".split()); w.writerows(rows)
for k, v in res.items():
    if k in ("ntrex", "flores"):
        for kk, vv in v.items(): print(k, kk, json.dumps(vv))
    else: print(k, json.dumps(v))
