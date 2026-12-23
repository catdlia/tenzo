"""B1 / D-A7 recounted: real llama.cpp weight formats (Q4_K_M) against the cache. python da7.py GGUF_DIR -> ../da7.json ; python da7.py GGUF_DIR DA6_DIR --selftest
With fewer than six models only the gates are printed: no r, no level (the verdict is opened once)."""
import csv, json, pathlib, sys
import numpy as np
import crit as K, variants as V
MS, LG = list(K.NEW), list(K.LANGS); AL = ("eng", *LG); Q = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"); T = V.table(); C = K.draws(10000); NB = len(C); IT = np.arange(32) % 2 == 0
G = pathlib.Path(sys.argv[1]); per = lambda s, c=C: (c @ s[:, 1]) / (c @ s[:, 0])      # s [window, (n, kl, nfp)]
def read(m):
    o = {}
    for l in AL:
        for r in csv.DictReader(open(G / f"{m}.cuda/ntrexgguf_{l}.csv")): o.setdefault((l, r["scheme"]), []).append([float(r[k]) for k in ("window", "n", "kl_sum", "nfp")])
    return {k: np.array(sorted(v))[:, 1:] for k, v in o.items()}
def gates(m, S):
    r = {}; hf = {l: T[m]["a", l, "", "u16"] for l in AL}
    r["32 windows, same tokens"] = all(len(S[l, q]) == 32 and np.array_equal(S[l, q][:, 0], hf[l]["n"]) for l in AL for q in Q)
    r["self KL per token, max"] = max(float(per(S[l, "self"], np.ones(len(S[l, "self"])))) for l in AL if (l, "self") in S)
    r["NLL against HF, max"] = max(abs(float(S[l, "Q4_K_M"][:, 2].sum() / hf[l]["nfp"].sum() - 1)) for l in AL)
    p = {(l, q): float(per(S[l, q], np.ones(32))) for l in AL for q in Q}
    r["Q8 < Q4 < Q2 everywhere"] = all(p[l, "Q8_0"] < p[l, "Q4_K_M"] < p[l, "Q2_K"] for l in AL); r["neighbours out of order"] = sum(p[l, a] >= p[l, b] for l in AL for a, b in zip(Q, Q[1:]))
    a = json.load(open(G / f"{m}.cuda/meta.json"))["gates"]; r["numpy KL (author's)"] = a["numpy_kl_window0_relative"]; r["Q4_K_M tied head"] = json.load(open(G / f"{m}.cuda/meta.json"))["formats"]["Q4_K_M"].get("tied")
    r["pass"] = r["32 windows, same tokens"] and r["self KL per token, max"] < 1e-6 and r["NLL against HF, max"] < .005 and r["Q8 < Q4 < Q2 everywhere"] and abs(a["numpy_kl_window0_relative"]) < 1e-6
    return r
half = lambda a, b: np.clip(.5 * np.log2(a / b), -1, 2)
def corr(a, b): a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True); return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))
rank = lambda x: x.argsort(1).argsort(1).astype(float)
def analyse(S, q="Q4_K_M", c=C):
    nb = len(c); D = np.stack([np.stack([half(per(S[m][l, q], c), per(S[m]["eng", q], c)) for l in LG]) for m in MS]); cache = lambda w: V.delta(T, MS, w)[0]; Kc = cache(c); Xs = V.preds(T, MS)
    r = corr(D, Kc); pick = np.random.default_rng(5).integers(0, 6, (nb - 1, 6)); b = r[pick, np.arange(1, nb)[:, None]].mean(1); ci = [float(r[:, 0].mean()), *map(float, np.percentile(b, [2.5, 97.5]))]
    e, o = IT[None].astype(float), (~IT)[None].astype(float); dh = lambda w: np.stack([np.stack([half(per(S[m][l, q], w), per(S[m]["eng", q], w)) for l in LG]) for m in MS]); cross = float(np.mean([corr(dh(e), cache(o)).mean(), corr(dh(o), cache(e)).mean()]))
    sp = corr(rank(D[..., :1]), rank(Kc[..., :1]))[:, 0]; sl, loo = K.slope(D, Xs, MS); s = [float(x) for x in sl[0]]
    ok = ci[1] > .5 and (sp > 0).sum() >= 5 and s[1] > 0 and min(loo) > 0 and cross > .5; no = ci[2] < .5 or s[2] * np.log(2) < .05
    res = lambda v: (v - v.mean(1, keepdims=True) - v.mean(0, keepdims=True) + v.mean()).ravel(); f = lambda x: [round(v, 3) for v in x]
    lv = D.mean(1); lb = lv[pick, np.arange(1, nb)[:, None]].mean(1)
    return dict(verdict="спростовано" if no else "підтверджено" if ok else "невизначено", r=f(ci), by_model=dict(zip(MS, f(r[:, 0].tolist()))), spearman=dict(zip(MS, f(sp.tolist()))), slope=f(s), without_family=f(loo), different_windows=round(cross, 3), r_without_language_means=round(float(np.corrcoef(res(D[..., 0]), res(Kc[..., 0]))[0, 1]), 3),
                r_without_greek=dict(zip(MS, f(corr(D[:, :6, :1], Kc[:, :6, :1])[:, 0].tolist()))), level=f([float(lv[:, 0].mean()), *np.percentile(lb, [2.5, 97.5])]), level_by_model=dict(zip(MS, f(lv[:, 0].tolist()))))
if __name__ == "__main__":
    if "--selftest" in sys.argv:      # the weights of D-A6 on our own grid (w16) in place of the real format, then the languages shuffled
        W = {}
        for m in MS:
            d = next((pathlib.Path(sys.argv[2]) / "results/2026-12-22_support/wq").glob(m + ".*"))
            for l in AL: W.setdefault(m, {})[l, "Q4_K_M"] = np.array(sorted([float(r[k]) for k in ("window", "n", "kl_sum", "n")] for r in csv.DictReader(open(d / f"ntrexwq_{l}.csv")) if r["scheme"] == "w16"))[:, 1:]
        c = K.draws(2000); a = analyse(W, c=c); print("w16 of D-A6:", json.dumps(a, ensure_ascii=False)); g = np.random.default_rng(9); n = {}
        for _ in range(30):
            Z = {m: {("eng", "Q4_K_M"): W[m]["eng", "Q4_K_M"], **{(l, "Q4_K_M"): W[m][k, "Q4_K_M"] for l, k in zip(LG, g.permutation(LG))}} for m in MS}; v = analyse(Z, c=c[:801])["verdict"]; n[v] = n.get(v, 0) + 1
        print("shuffled:", n); sys.exit()
    have = [m for m in MS if (G / f"{m}.cuda/meta.json").exists()]; S = {m: read(m) for m in have}; R = {"gates": {m: gates(m, S[m]) for m in have}}
    for m, v in R["gates"].items(): print(m, json.dumps(v, ensure_ascii=False))
    if sum(v["pass"] for v in R["gates"].values()) < 6: print(f"{len(have)} models of 6: no verdict, nothing else is printed"); sys.exit()
    R["Q4_K_M"] = analyse(S)
    for q in Q:
        if q != "Q4_K_M": R[q] = {k: v for k, v in analyse(S, q).items() if k != "verdict"}
    (K.HERE / "da7.json").write_text(json.dumps(R, indent=1, ensure_ascii=False)); [print(k, json.dumps(v, ensure_ascii=False)) for k, v in R.items() if k != "gates"]
