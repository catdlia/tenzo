"""C9: can the sibling result be broken? python siblings.py DIR_9B DIR_4B(bits-raw/all) -> ../siblings.json"""
import csv, json, pathlib, sys
import numpy as np
D9, D4 = map(pathlib.Path, sys.argv[1:3]); O = pathlib.Path(__file__).resolve().parent.parent; LG = ["eng", "ukr", "bul", "pol", "ces", "deu", "tur", "ell"]; OT = LG[3:]; NW = 32; R = {}
W = np.vstack([np.ones(NW), np.random.default_rng(0).multinomial(NW, np.ones(NW) / NW, 4000)])
ci = lambda v: [round(float(v[0]), 3), *[round(float(q), 3) for q in np.nanpercentile(v[1:], [2.5, 97.5])]]
def load9(m, co, var):
    T = {}
    for r in csv.DictReader(open(D9 / f"{m}.legacy32/windows.csv")):
        if (r["corpus"], r["variant"]) != (co, var) or r["scheme"] in ("noq",): continue
        T.setdefault((r["lang"], r["scheme"]), np.zeros((NW, 3)))[int(r["window"])] = float(r["kl"]), float(r["n"]), float(r["nfp"])
    # variant b: English rows are matched to a partner language (column partner)
    if var == "b":
        T = {}
        for r in csv.DictReader(open(D9 / f"{m}.legacy32/windows.csv")):
            if (r["corpus"], r["variant"]) != (co, var) or r["scheme"] == "noq": continue
            T.setdefault((r["lang"] if r["lang"] != "eng" else "eng|" + r["partner"], r["scheme"]), np.zeros((NW, 3)))[int(r["window"])] = float(r["kl"]), float(r["n"]), float(r["nfp"])
    return T
def load4(m, co, var="a"):
    T = {}
    for l in LG:
        for r in csv.DictReader(open(D4 / f"{m}.legacy32/{co}_{l}.csv")):
            if r["scheme"] != "noq" and int(r["window"]) < NW: T.setdefault((l, r["scheme"]), np.zeros((NW, 4)))[int(r["window"])] = float(r["kl_sum"]), float(r["n"]), -float(r["lp_fp_sum"]), float(r.get("p2_sum") or "nan")
    return T
def bits(T, l, target):       # log2 of the levels at which ln KL equals target
    S = sorted((int(s[1:]) for x, s in T if x == l and s[0] == "u")); x = np.log2(S); y = np.stack([lk(T, l, L) for L in S], 1); y = np.minimum.accumulate(y, 1)
    i = np.clip((y > target[:, None]).sum(1) - 1, 0, len(S) - 2); r = np.arange(len(y)); return x[i] + (target - y[r, i]) / (y[r, i + 1] - y[r, i]) * (x[i + 1] - x[i])
lk = lambda T, l, L=16: np.log((W @ T[l, f"u{L}"][:, 0]) / (W @ T[l, f"u{L}"][:, 1]))
F = {"4B-PT": (load4, "gemma-3-4b-pt", "mamaylm-4b", "bggpt-4b"), "9B": (load9, "gemma-2-9b-it", "mamaylm-9b", "bggpt-9b"), "4B": (load4, "gemma-3-4b-it", "mamaylm-4b", "bggpt-4b")}
for fam, (load, base, ma, bg) in F.items():
    for co in ("ntrex", "wmt24pp"):
        if fam == "4B-PT" and co != "ntrex": continue
        T = {m: load(m, co, "a") for m in (base, ma, bg)}; n = lambda m, l: T[m][l, "u16"][:, 1]; assert all(np.array_equal(n(base, l), n(m, l)) for m in (ma, bg) for l in LG); o = R[f"{fam} {co}"] = {}
        d = {m: {l: bits(t, l, lk(t, "eng")) - 4 for l in LG} for m, t in T.items()}; o["surcharge"] = {m: {l: ci(v) for l, v in x.items() if l != "eng"} for m, x in d.items()}
        S = ((d[bg]["ukr"] - d[ma]["ukr"]) + (d[ma]["bul"] - d[bg]["bul"])) / 2; o["S_bits"] = ci(S)
        o["children_minus_base_surcharge"] = {m: {l: ci(d[m][l] - d[base][l]) for l in LG[1:]} for m in (ma, bg)}
        a = {m: {l: lk(T[m], l) - lk(T[base], l) for l in LG} for m in (ma, bg)}; o["ln_KL_child_over_base"] = {m: {l: ci(v) for l, v in x.items()} for m, x in a.items()}
        own, oth = a[ma]["ukr"] + a[bg]["bul"], a[bg]["ukr"] + a[ma]["bul"]; o["S_lnKL"], o["share_own_cheaper_lnKL"] = ci((oth - own) / 2), ci(-own / (oth - own))
        t = lk(T[base], "eng"); b = {m: {l: bits(T[m], l, t) - bits(T[base], l, t) for l in LG} for m in (ma, bg)}; o["bits_fixed_target_child_minus_base"] = {m: {l: ci(v) for l, v in x.items()} for m, x in b.items()}
        own, oth = b[ma]["ukr"] + b[bg]["bul"], b[bg]["ukr"] + b[ma]["bul"]; o["S_bits_fixed_target"], o["share_own_cheaper_bits"] = ci((oth - own) / 2), ci(-own / (oth - own))
        o["untaught_five"] = {m: dict(mean_ln=ci(np.mean([a[m][l] for l in OT], 0)), mean_bits=ci(np.mean([b[m][l] for l in OT], 0)), above_zero=int(sum(a[m][l][0] > 0 for l in OT))) for m in (ma, bg)}
        o["taught_minus_untaught_ln"] = {m: ci(a[m][w] - np.mean([a[m][l] for l in OT], 0)) for m, w in ((ma, "ukr"), (bg, "bul"))}
        md = lambda m, l: float(np.median(np.log((T[m][l, "u16"][:, 0]) / (T[base][l, "u16"][:, 0])))); o["median_window_ln_KL_child_over_base"] = {m: {l: round(md(m, l), 3) for l in LG} for m in (ma, bg)}
        o["windows_where_taught_fell"] = {m: int((T[m][w, "u16"][:, 0] < T[base][w, "u16"][:, 0]).sum()) for m, w in ((ma, "ukr"), (bg, "bul"))}
        o["taught_surcharge"] = {m: ci(d[m][w]) for m, w in ((ma, "ukr"), (bg, "bul"))}; o["KL16"] = {m: {l: round(float(np.exp(lk(T[m], l)[0])), 4) for l in LG} for m in T}
        nl = lambda m, l: np.log((W @ T[m][l, "u16" if fam[:2] == "4B" else "fp"][:, 2]) / (W @ T[m][l, "u16" if fam[:2] == "4B" else "fp"][:, 1])); o["ln_NLL_child_over_base"] = {m: {l: ci(nl(m, l) - nl(base, l)) for l in LG} for m in (ma, bg)}
        if fam[:2] == "4B":
            q = lambda m, l: np.log(1 - (W @ T[m][l, "u16"][:, 3]) / (W @ T[m][l, "u16"][:, 1]))
        else:                      # only the pooled mean is stored: point value, no interval
            P = {(m, r["lang"]): float(r["p2_mean"]) for m in T for r in csv.DictReader(open(D9 / f"{m}.legacy32/tokens_summary.csv")) if (r["corpus"], r["scheme"]) == (co, "u16")}; q = lambda m, l: np.full(len(W), np.log(1 - P[m, l]))
        N = {m: {l: bits(T[m], "eng", lk(T[m], "eng") - (q(m, l) - q(m, "eng"))) - 4 for l in LG} for m in T}   # noise KL of language l = ratio * KL_EN at every level
        NS = ((N[bg]["ukr"] - N[ma]["ukr"]) + (N[ma]["bul"] - N[bg]["bul"])) / 2
        o["noise_N1_S_bits"], o["noise_share"] = ci(NS), round(float(NS[0] / S[0]), 2); o["rule_R"] = {c: ci(NS - c * S) for c in (.75, .5, 1.)}
        if fam == "9B":            # aligned positions, English matched to each partner
            B = {m: load9(m, co, "b") for m in (base, ma, bg)}; e = lambda m, l: bits(B[m], l, lk(B[m], "eng|" + l)) - 4 if ("eng|" + l, "u16") in B[m] else bits(B[m], l, lk(T[m], "eng")) - 4
            o["aligned"] = dict(own_English_anchor=("eng|ukr", "u16") in B[ma], S_bits=ci(((e(bg, "ukr") - e(ma, "ukr")) + (e(ma, "bul") - e(bg, "bul"))) / 2), surcharge_taught={m: ci(e(m, w)) for m, w in ((ma, "ukr"), (bg, "bul"))}); al = {m: {l: lk(B[m], l) - lk(B[base], l) for l in ("ukr", "bul")} for m in (ma, bg)}; o["aligned"]["ln_KL_own"] = {ma: ci(al[ma]["ukr"]), bg: ci(al[bg]["bul"])}
(O / "siblings.json").write_text(json.dumps(R, indent=1))
for k, o in R.items():
    print("=====", k)
    for a, v in o.items():
        if isinstance(v, dict) and all(isinstance(x, dict) for x in v.values()): [print(" ", a, m, {l: (x[0] if isinstance(x, list) and a in ("surcharge", "children_minus_base_surcharge", "ln_NLL_child_over_base", "bits_fixed_target_child_minus_base") else x) for l, x in y.items()}) for m, y in v.items()]
        else: print(" ", a, v)
