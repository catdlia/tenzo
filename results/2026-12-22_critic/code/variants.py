"""Tables and rules on ../tokens_windows.csv; the closed list of variants of C3. python variants.py -> ../variants.csv"""
import csv, gzip, itertools, json, sys
import numpy as np
import crit as K
_T = {}


def table():
    if not _T:
        tmp = {}
        for r in csv.DictReader(gzip.open(K.HERE / "tokens_windows.csv.gz", "rt")):
            tmp.setdefault((r["model"], r["variant"], r["lang"], r["partner"], r["scheme"]), []).append([float(r[k]) for k in ("n", "nfp", "p2", "kl", "dh", "ek", "ev")])
        for (m, *k), v in tmp.items():
            _T.setdefault(m, {})[tuple(k)] = dict(zip(("n", "nfp", "p2", "kl", "dh", "ek", "ev"), np.array(v).T))
    return _T


_C = {}


def mean_kl(x, C, median):
    k = (id(x), id(C), median)                    # tables and draws live as long as the process: ids are stable
    if k not in _C:
        _C[k] = _mean_kl(x, C, median)
    return _C[k]


def _mean_kl(x, C, median):
    if not median:
        return (C @ x["kl"]) / (C @ x["n"])
    r = x["kl"] / x["n"]; o = np.argsort(r); w = np.cumsum(C[:, o], 1)                       # weighted median of the window means (midpoint for even totals)
    h = w[:, -1:] / 2; lo = np.argmax(w >= h, 1); hi = np.argmax(w > h, 1)
    return (r[o][lo] + r[o][hi]) / 2


def delta(T, ms, C, target=16, var="a", median=False, langs=K.LANGS, same_text=False, noise=False):
    """[models, langs, 1 + B], share of cells whose full-sample target lies outside the measured levels"""
    D, ex = np.empty((len(ms), len(langs), len(C))), 0
    for i, m in enumerate(ms):
        for j, l in enumerate(langs):
            e = lambda s: T[m][var, "eng", l if var == "b" else "", s]
            x = lambda s: T[m][var, l, "", s]
            lv = [L for L in K.GRID if (var, l, "", f"u{L}") in T[m]]
            t = np.log(mean_kl(e(f"u{target}"), C, median))
            if same_text:
                t = t - np.log((C @ x("u16")["n"]) / (C @ e("u16")["n"]))
            b, o = K.crossing(np.log2(lv), np.stack([np.log(mean_kl(x(f"u{L}"), C, median)) for L in lv], -1), t)
            b0 = np.log2(target); D[i, j] = np.clip(b - b0, np.log2(lv[0]) - 1 - b0 if target == 8 else -1, 2); ex += bool(o[0])
            if noise:
                p = lambda q: 1 - (C @ q["p2"]) / (C @ q["n"])
                D[i, j] -= 0.5 * np.log2(p(x("u16")) / p(e("u16")))
    return D, ex / D[..., 0].size


def preds(T, ms, unit=None, langs=K.LANGS, windows=slice(None)):
    """ln NLL per character (or byte) and ln tokens per character against English, all scored positions"""
    u = unit or K.chars()["ntrex"]; u = {l: np.asarray(v, float)[windows].sum() for l, v in u.items()}
    g = lambda m, l, f: T[m]["a", l, "", "u16"][f][windows].sum() / u[l]
    return [np.array([[np.log(g(m, l, f) / g(m, "eng", f)) for l in langs] for m in ms]) for f in ("nfp", "n")]


def usable(T, ms, target, langs):
    return [m for m in ms if target != 32 or all(("a", l, "", "u64") in T[m] for l in ("eng", *langs))]


def rule_d1(T, C, langs=K.LANGS, drop=(), nperm=20000, **kw):
    lab = {m: [v for v, l in zip(x, K.LANGS) if l in langs] for m, x in K.labels().items() if m in T and m not in drop and K.FAM[m] not in drop}
    lab = {m: lab[m] for m in usable(T, lab, kw.get("target", 16), langs)}
    ms = [m for m in lab if 0 < sum(lab[m]) < len(langs)]; r = {}
    if len(ms) >= 6 and len(K.families(ms)) >= 4:
        D, _ = delta(T, ms, C, langs=langs, **kw); Y = np.array([lab[m] for m in ms], bool)
        diff = lambda x, y: (x * ~y).sum(-1) / (~y).sum(-1) - (x * y).sum(-1) / y.sum(-1)
        v = np.stack([diff(D[i].T, Y[i]) for i in range(len(ms))]); p, lo, hi = K.fam_boot(v, ms); rng = np.random.default_rng(2)
        q = np.stack([diff(D[i, :, 0][None], rng.permuted(np.tile(Y[i], (nperm, 1)), axis=1)) for i in range(len(ms))]); q = np.mean([q[g].mean(0) for g in K.families(ms)], 0)
        pv = (1 + (q >= p - 1e-12).sum()) / (1 + nperm); r["D1"] = (p, lo, hi, bool(lo > 0 and pv < 0.01), f"p={pv:.4f} models={len(ms)}")
    else:
        r["D1"] = (np.nan,) * 3 + (None, f"models={len(ms)}")
    al = list(lab)
    if len(K.families(al)) >= 4:
        D, _ = delta(T, al, C, langs=langs, **kw); s, _ = K.slope(D, [np.array([lab[m] for m in al], float)], al, True); r["D1_lang"] = (*s[0], bool(s[0][2] < 0), f"models={len(al)}")
    else:
        r["D1_lang"] = (np.nan,) * 3 + (None, f"models={len(al)}")
    return r


def rule_d2(T, C, langs=K.LANGS, drop=(), **kw):
    P = [p for p in K.PAIRS if p[2] in langs and p[3] not in drop and not set(p[:2]) & set(drop) and all(("a", l, "", "u16") in T[m] for m in p[:2] for l in langs)]
    if len(P) < 2:
        return {k: (np.nan,) * 3 + (None, f"pairs={len(P)}") for k in ("D2_drop", "D2_did")}
    dr, dd = [], []
    for b, a, x, _ in P:
        d = delta(T, [b], C, langs=langs, **kw)[0][0] - delta(T, [a], C, langs=langs, **kw)[0][0]; i = langs.index(x)
        dr.append(d[i]); dd.append(d[i] - np.delete(d, i, 0).mean(0))
    r = {}
    for k, v in (("D2_drop", np.stack(dr)), ("D2_did", np.stack(dd))):
        pick = np.random.default_rng(1).integers(0, len(P), (v.shape[1] - 1, len(P))); b = np.take_along_axis(v[:, 1:].T, pick, 1).mean(1); lo, hi = np.percentile(b, [2.5, 97.5])
        r[k] = (v[:, 0].mean(), lo, hi, bool(lo > 0), f"pairs={len(P)}")
    return r


def rule_d6(T, C, langs=K.LANGS, drop=(), unit=None, **kw):
    ms = [m for m in usable(T, K.NEW, kw.get("target", 16), langs) if m not in drop and K.FAM[m] not in drop]; X = preds(T, ms, unit, langs); D, ex = delta(T, ms, C, langs=langs, **kw); N, _ = delta(T, ms, C, langs=langs, noise=True, **kw); r = {}
    for k, d, x, lg in (("D6", D, X, False), ("D6_lang", D, X, True), ("D6_notok", D, X[:1], False), ("D6_minus_noise", N, X, False), ("D6_notok_lang", D, X[:1], True)):
        s, loo = K.slope(d, x, ms, lg); r[k] = (*s[0], bool(s[0][1] > 0 and (k != "D6" or min(loo) > 0)) if len(ms) >= 4 else None, f"families={len(ms)} outside={ex:.2f}")
    return r


def rule_text(T, C, langs=K.LANGS, drop=(), **kw):
    ms = [m for m in usable(T, K.LEVEL12, kw.get("target", 16), langs) if m not in drop and K.FAM[m] not in drop]; var = kw.get("var", "a")
    E, ex = delta(T, ms, C, langs=langs, same_text=True, **kw); g = lambda m, l: C @ T[m][var, l, "", "u16"]["n"]; e = lambda m, l: C @ T[m][var, "eng", l if var == "b" else "", "u16"]["n"]
    H = np.stack([[0.5 * np.log2(g(m, l) / e(m, l)) for l in langs] for m in ms]); D, _ = delta(T, ms, C, langs=langs, **kw); r = {}
    for k, v in (("text_total", E), ("text_rest", E - H), ("level_per_token", D)):
        a = K.fam_boot(v.mean(1), ms); r[k] = (*a, bool(a[1] > 0), f"families={len(K.families(ms))} outside={ex:.2f} negative_cells={int((v[..., 0] < 0).sum())}/{v[..., 0].size}")
    return r


def main(nb):
    T, C = table(), K.draws(nb); by = json.loads((K.HERE / "bytes.json").read_text()); out = []
    def run(kind, name, rules=(rule_d1, rule_d2, rule_d6, rule_text), **kw):
        for f in rules:
            for k, v in f(T, C, **kw).items():
                out.append([kind, name, k, *(f"{x:.4f}" for x in v[:3]), "" if v[3] is None else int(v[3]), v[4]])
    for v, md, t in itertools.product(("a", "b", "s32"), (False, True), (8, 16, 32)):
        nm = f"L={t} pos={v} {'median' if md else 'sum'}"; kw = dict(target=t, var=v, median=md)
        run("grid", nm + " char", **kw); run("grid", nm + " byte", rules=(rule_d6,), unit=by, **kw)
    for l in K.LANGS: run("drop_language", l, langs=tuple(x for x in K.LANGS if x != l))
    for f in sorted(set(K.FAM.values())): run("drop_family", f, drop=(f,))
    for m in ("llama-3.2-1b", "llama-3.2-3b"): run("drop_model", m, drop=(m,))
    with open(K.HERE / "variants.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow("kind variant claim point lo hi holds note".split()); w.writerows(out)
    show = lambda q: [print(f"  {r[1]:32s} {r[2]:16s} {r[3]} [{r[4]}, {r[5]}] {r[6]} {r[7]}") for r in out if q(r)]
    print("BASE"); show(lambda r: r[1] == "L=16 pos=a sum char")
    for c in dict.fromkeys(r[2] for r in out):
        g = lambda kinds: [r for r in out if r[2] == c and r[0] in kinds and not (c in ("D6_lang", "D6_notok_lang") and "byte" in r[1])]
        a, b = g(("grid",)), g(("drop_language", "drop_family", "drop_model")); f = lambda z: f"{sum(r[6] == 1 for r in z)}/{sum(r[6] != '' for r in z)} (n/a {sum(r[6] == '' for r in z)})"
        print(f"{c:16s} grid {f(a):18s} leave-one-out {f(b)}")
    print("FAILS"); show(lambda r: r[6] == 0 and r[2] in ("D1", "D6", "D6_lang", "text_rest", "D6_minus_noise", "level_per_token"))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 10000)
