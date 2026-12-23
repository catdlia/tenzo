"""C7: can "weights and cache order the languages alike" (D-A6) be broken? python da6.py DIR (git archive of dc1a9de: results/2026-12-22_support/{wq,iso,delta.csv}) -> ../da6.json"""
import csv, json, pathlib, sys
import numpy as np
import crit as K, variants as V
D = pathlib.Path(sys.argv[1]) / "results/2026-12-22_support"; MS, LG = list(K.NEW), list(K.LANGS); C = K.draws(4000); NB = len(C); res = {}; assert len({K.FAM[m] for m in MS}) == 6
def load(part, m):
    o = {}; d = next(p for p in (D / part).iterdir() if p.name.startswith(m + "."))
    for l in ("eng", *LG):
        for r in csv.DictReader(open(d / f"ntrex{part}_{l}.csv")): o.setdefault((l, r["scheme"]), []).append([float(r[k]) for k in ("window", "n", "kl_sum", "dh_rel_sum", "ent_sum", "p2_sum", "lp_fp_sum")])
    return {k: dict(zip(("n", "kl", "dh", "ent", "p2", "lp"), np.array(sorted(v)).T[1:])) for k, v in o.items()}
T = V.table(); W = {m: load("wq", m) for m in MS}; I = {m: load("iso", m) for m in MS}; c = {m: {(l, s): T[m]["a", l, "", s] for l in ("eng", *LG) for s in [f"u{L}" for L in K.GRID]} for m in MS}
for m in MS:
    for l in LG: assert np.array_equal(W[m][l, "w16"]["n"], c[m][l, "u16"]["n"]) and np.array_equal(I[m][l, "iso0.0064"]["n"], c[m][l, "u16"]["n"])
rat = lambda t, l, s, f="kl", g="n": np.log((C @ t[l, s][f]) / (C @ t[l, s][g]))
rel = lambda t, s, f="kl", g="n": np.stack([rat(t, l, s, f, g) - rat(t, "eng", s, f, g) for l in LG])     # [lang, B]
lev = {m: min((s for l, s in I[m] if l == "eng"), key=lambda s: abs(rat(I[m], "eng", s)[0] - rat(c[m], "eng", "u16")[0])) for m in MS}; res["iso_level"] = lev
Y = {"cache": np.stack([rel(c[m], "u16") for m in MS]), "weights": np.stack([rel(W[m], "w16") for m in MS]), "iso": np.stack([rel(I[m], lev[m]) for m in MS])}   # [model, lang, B]
def dlt(t, pre):
    b = np.log2(K.GRID); o = []
    for l in LG: y = np.stack([rat(t, l, f"{pre}{L}") for L in K.GRID], -1); o.append(np.clip(K.crossing(b, y, rat(t, "eng", pre + "16"))[0] - 4, -1, 2))
    return np.stack(o)
DL = {"cache": np.stack([dlt(c[m], "u") for m in MS]), "weights": np.stack([dlt(W[m], "w") for m in MS])}
cen = lambda x: x - x.mean(1, keepdims=True)
def corr(a, b): a, b = cen(a), cen(b); return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))   # [model, B]
pick = np.random.default_rng(1).integers(0, 6, (NB - 1, 6)); wt = np.ones((6, NB)); wt[:, 1:] = 0; np.add.at(wt, (pick.T, np.arange(1, NB)), 1)
ci = lambda v: [round(float(v[0]), 3), *[round(float(q), 3) for q in np.percentile(v[1:], [2.5, 97.5])]]
mean_r = lambda a, b: {"mean": ci((corr(a, b) * wt).sum(0) / 6), "by_model": dict(zip(MS, np.round(corr(a, b)[:, 0], 2).tolist()))}
def resid(y, Z):    # one coefficient per covariate for all models, families resampled with their weights
    y = cen(y); Z = np.stack([np.broadcast_to(cen(z), y.shape) for z in Z], -1); A = np.einsum("mlbi,mlbj,mb->bij", Z, Z, wt); r = np.einsum("mlbi,mlb,mb->bi", Z, y, wt); return y - np.einsum("mlbi,bi->mlb", Z, np.linalg.solve(A, r[..., None])[..., 0])
res["r_delta"] = mean_r(DL["cache"], DL["weights"]); res["r_level16"] = mean_r(Y["cache"], Y["weights"])
for a in ("cache", "weights"): res["r_iso_" + a] = mean_r(Y["iso"], Y[a])
res["r_iso_deltas"] = {a: mean_r(Y["iso"], DL[a]) for a in DL}
# a) another corpus
dc = {(r["corpus"], r["model"], r["lang"]): r for r in csv.DictReader(open(D / "delta.csv"))}
res["other_corpus"] = {}
for m, k in (("salamandra-2b", "flores"), ("tinyllama-1.1b", "wmt24pp")):
    w = DL["weights"][MS.index(m), :, 0]; f = lambda k: np.array([float(dc[k, m, l]["delta"]) for l in LG]); res["other_corpus"][m] = {f"weights ntrex ~ cache {k}": round(float(np.corrcoef(w, f(k))[0, 1]), 3), "weights ntrex ~ cache ntrex": round(float(np.corrcoef(w, f("ntrex"))[0, 1]), 3), f"cache ntrex ~ cache {k}": round(float(np.corrcoef(f("ntrex"), f(k))[0, 1]), 3)}
# b) residuals after the uniform noise, permutation null
rc, rw = resid(Y["cache"], [Y["iso"]]), resid(Y["weights"], [Y["iso"]]); obs = corr(rc, rw)[:, 0]; g = np.random.default_rng(2); N = 20000
cw, cc = rw[..., 0], rc[..., 0]; P = np.stack([np.take_along_axis(np.broadcast_to(cw[i], (N, 7)), g.permuted(np.tile(np.arange(7), (N, 1)), axis=1), 1) for i in range(6)], 1)    # [N, model, lang]
r2 = lambda a, b: ((a - a.mean(-1, keepdims=True)) * (b - b.mean(-1, keepdims=True))).sum(-1) / np.sqrt(((a - a.mean(-1, keepdims=True)) ** 2).sum(-1) * ((b - b.mean(-1, keepdims=True)) ** 2).sum(-1))
null = r2(P, cc[None]).mean(1); full = r2(P + (cen(Y["weights"])[..., 0] - cw)[None], cen(Y["cache"])[..., 0][None]).mean(1)
res["residual_after_iso"] = {**mean_r(rc, rw), "permutation_p": float((1 + (null >= obs.mean()).sum()) / (1 + N)), "full_r_if_residuals_unrelated": [round(float(x), 3) for x in (full.mean(), *np.percentile(full, [2.5, 97.5]))], "share_of_variance_left": {a: round(float((x[..., 0] ** 2).sum() / (cen(Y[a])[..., 0] ** 2).sum()), 3) for a, x in (("cache", rc), ("weights", rw))}}
# c) one quantity of the language
fp = lambda f: np.stack([np.stack([np.log(abs(C @ W[m][l, "w16"][f]) / (C @ W[m][l, "w16"]["n"])) - np.log(abs(C @ W[m]["eng", "w16"][f]) / (C @ W[m]["eng", "w16"]["n"])) for l in LG]) for m in MS])
st = lambda k: np.repeat(np.array([[float(dc["ntrex", m, l][k]) for l in LG] for m in MS])[..., None], NB, -1)
Z = {"entropy": fp("ent"), "sum p^2": fp("p2"), "NLL per token": fp("lp"), "NLL per char": st("ln_nll_per_char_vs_eng"), "tokens per char": st("ln_tokens_per_char_vs_eng"), "uniform noise": Y["iso"]}
sets = {k: [v] for k, v in Z.items()}; sets["entropy + tokens per char"] = [Z["entropy"], Z["tokens per char"]]; sets["uniform noise + tokens per char"] = [Z["uniform noise"], Z["tokens per char"]]; sets["NLL per char + tokens per char"] = [Z["NLL per char"], Z["tokens per char"]]
res["partial_r"] = {k: {**mean_r(resid(Y["cache"], z), resid(Y["weights"], z)), "left_cache": round(float((resid(Y["cache"], z)[..., 0] ** 2).sum() / (cen(Y["cache"])[..., 0] ** 2).sum()), 2)} for k, z in sets.items()}
# d) y = A (error of the last state) + B (uniform noise) + C (direction)
A = {"cache": np.stack([rel(c[m], "u16", "dh") for m in MS]), "weights": np.stack([rel(W[m], "w16", "dh") for m in MS])}; B = np.stack([rel(I[m], lev[m], "kl", "dh") for m in MS]); Cc = {a: Y[a] - A[a] - B for a in A}
res["A_error_of_state"], res["C_direction"] = mean_r(A["cache"], A["weights"]), mean_r(Cc["cache"], Cc["weights"]); res["A_plus_C"] = mean_r(A["cache"] + Cc["cache"], A["weights"] + Cc["weights"])
pc = {"A": A["cache"], "B": B, "C": Cc["cache"]}; pw = {"A": A["weights"], "B": B, "C": Cc["weights"]}; cov = lambda x, y: (cen(x)[..., 0] * cen(y)[..., 0]).sum(1); tot = cov(Y["cache"], Y["weights"])
res["covariance_shares"] = {f"{i}_cache {j}_weights": round(float(cov(pc[i], pw[j]).sum() / tot.sum()), 3) for i in pc for j in pw}; res["within_model_sd"] = {**{f"{k}_cache": round(float(np.sqrt((cen(v)[..., 0] ** 2).mean())), 3) for k, v in pc.items()}, **{f"{k}_weights": round(float(np.sqrt((cen(v)[..., 0] ** 2).mean())), 3) for k, v in pw.items()}}
(K.HERE / "da6.json").write_text(json.dumps(res, indent=1))
for k, v in res.items(): print(k, json.dumps(v))
