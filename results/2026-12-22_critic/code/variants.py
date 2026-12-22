"""Tables and rules on ../tokens_windows.csv; the closed list of variants of C3. python variants.py -> ../variants.csv"""
import csv, itertools, json, sys
import numpy as np
import crit as K
_T = {}


def table():
    if not _T:
        tmp = {}
        for r in csv.DictReader(open(K.HERE / "tokens_windows.csv")):
            tmp.setdefault((r["model"], r["variant"], r["lang"], r["partner"], r["scheme"]), []).append([float(r[k]) for k in ("n", "nfp", "p2", "kl", "dh", "ek", "ev")])
        for (m, *k), v in tmp.items():
            _T.setdefault(m, {})[tuple(k)] = dict(zip(("n", "nfp", "p2", "kl", "dh", "ek", "ev"), np.array(v).T))
    return _T


def mean_kl(x, C, median):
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
