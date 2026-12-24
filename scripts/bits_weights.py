#!/usr/bin/env python3
"""Amendment D-A6: does an error of the weights, with the cache untouched, order the languages of a model as an error of the cache does?

    python scripts/bits_weights.py WQ_DIR     WQ_DIR: bits/ of the kernel with --stage wq; writes results/2026-12-22_support/{weights.csv, weights.json}
    python scripts/bits_weights.py siblings WQ_DIR [9b]     MamayLM-4B against BgGPT-4B (or the 9B pair); writes weights_siblings.json (weights_siblings_9b.json)
    python scripts/bits_weights.py selftest   how often the rule says yes on synthetic deltas
"""
import csv
import json
import pathlib
import sys

import numpy as np

import bits_analyze as A
import bits_support as B

GRID = (8, 11, 16, 23, 32, 64)


def corr(a, b):
    a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def order(W, K, seed=B.SEED + 6):
    """W, K: [models, languages, draws] of one model per family. Mean over models of the Pearson r of the two orders; bootstrap over models, then windows (same draw in both)."""
    n, _, nd = W.shape
    r = corr(np.moveaxis(W, 1, -1), np.moveaxis(K, 1, -1))              # [models, draws]
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n, (nd - 1, n))
    boot = r[pick, np.arange(1, nd)[:, None]].mean(-1)
    rank = lambda v: v[:, :, 0].argsort(1).argsort(1).astype(float)
    rho = corr(rank(W), rank(K))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return dict(point=float(r[:, 0].mean()), lo=float(lo), hi=float(hi), by_model=r[:, 0].tolist(), spearman=rho.tolist())


def levels(P, seed=B.SEED + 7):
    """P: {name: [models, languages, draws]}, one model per family. Mean over languages of each model, and the mean over models with a bootstrap over models, then windows (same draws for every name)."""
    n, _, nd = next(iter(P.values())).shape
    pick = np.random.default_rng(seed).integers(0, n, (nd - 1, n))
    out = {}
    for k, v in P.items():
        m = v.mean(1)
        lo, hi = np.nanpercentile(m[pick, np.arange(1, nd)[:, None]].mean(-1), [2.5, 97.5])
        out[k] = dict(point=float(m[:, 0].mean()), lo=float(lo), hi=float(hi), by_model=m[:, 0].tolist())
    return out


def verdict(o, slope):
    """The rule of D-A6. slope: result of B.d6 on delta_weights."""
    if o["hi"] < 0.5 or slope["nll"]["hi"] * np.log(2) < 0.05:
        return "спростовано"
    ok = o["lo"] > 0.5 and np.mean(np.array(o["spearman"]) > 0) >= 5 / 6 and slope["nll"]["lo"] > 0 and min(slope["without_family"].values()) > 0
    return "підтверджено" if ok else "невизначено"


def selftest():
    rng = np.random.default_rng(3)
    for tag, share in (("independent orders", 0.0), ("half of the variance shared", 0.5), ("same order", 1.0)):
        yes = no = 0
        for _ in range(200):
            c = rng.normal(0, 0.15, (6, 7, 1))
            w = np.sqrt(share) * c + np.sqrt(1 - share) * rng.normal(0, 0.15, (6, 7, 1))
            noise = lambda: rng.normal(0, 0.035, (6, 7, 1)) + rng.normal(0, 0.035, (6, 7, 1001))
            o = order(w + noise(), c + noise())
            yes, no = yes + (o["lo"] > 0.5 and np.mean(np.array(o["spearman"]) > 0) >= 5 / 6), no + (o["hi"] < 0.5)
        print(f"{tag}: order part confirmed {yes / 200:.2f}, refuted {no / 200:.2f}")


SIBLINGS = {"4b": ("mamaylm-4b", "bggpt-4b", "ukr", "bul"), "9b": ("mamaylm-9b", "bggpt-9b", "ukr", "bul"), "7b": ("bielik-7b", "leolm-7b", "pol", "deu")}


def sibling_verdict(q, x, y):
    """The stricter outcome first: a small effect can meet both thresholds."""
    return "не повторено" if q["mean"]["hi"] < 0.12 else "повторено" if min(q[x]["lo"], q[y]["lo"]) > 0 else "невизначено"


def siblings_cache():
    """The same rule for the cache, from verdicts.json of bits_support.py: every pair on both corpora."""
    V = json.loads((B.OUT / "verdicts.json").read_text())["D2_siblings"]
    out = {}
    for size, (m, b, x, y) in SIBLINGS.items():
        for c in ("ntrex", "wmt24pp"):
            for q in [r for k, r in V[f"{c} a"].items() if m in k and b in k]:
                out[f"{size} {c}"] = dict(verdict=sibling_verdict(q, x, y), **q)
                print(size, c, out[f"{size} {c}"]["verdict"], {k: [round(q[k][i], 3) for i in ("point", "lo", "hi")] for k in (x, y, "mean")})
    (B.OUT / "cache_siblings.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


def siblings(root, size="4b"):
    """Two adaptations of one base under quantized weights: is the taught language cheaper than in the sibling? Rules of 23.12 in PLAN.md, before the data. The verdict needs English and the two taught languages; other languages are printed when both models have them."""
    m, b, one, two = SIBLINGS[size]
    langs = [x for x in B.LANGS if x in (one, two) or all((pathlib.Path(root) / f"{n}.legacy32/ntrexwq_{x}.csv").exists() for n in (m, b))]
    C = A.draws((lambda g: (A.draws(g), g)[1])(np.random.default_rng(B.SEED)))         # the NTREX draws of main()
    D = {}
    for n in (m, b):
        S = {}
        for x in ("eng", *langs):
            w = {}
            for q in csv.DictReader(open(pathlib.Path(root) / f"{n}.legacy32/ntrexwq_{x}.csv")):
                w.setdefault(int(q["scheme"][1:]), []).append((float(q["kl_sum"]), int(q["n"])))
            v = {L: np.array(w[L], float).T for L in GRID}
            assert all(v[L].shape[1] == C.shape[1] for L in GRID), (n, x)
            S[x] = np.stack([(C @ v[L][0]) / (C @ v[L][1]) for L in GRID], -1)
            assert all(np.diff(S[x][0]) < 0), (n, x, S[x][0])
        D[n] = {x: np.clip(A.b_at(S["eng"][:, 2], np.log2(GRID), np.log(S[x]))[0] - 4, -1, 2) for x in langs}
    o = B.siblings(D, [("base", m, one, {one}), ("base", b, two, {two})])
    (q,) = o.values()
    v = sibling_verdict(q, one, two)
    out = dict(verdict=v, **q, deltas={n: {x: A.ci(d) for x, d in e.items()} for n, e in D.items()})
    (B.OUT / ("weights_siblings.json" if size == "4b" else f"weights_siblings_{size}.json")).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(v, q)


def main():
    rng = np.random.default_rng(B.SEED)
    A.draws(rng)
    C = A.draws(rng)
    ch = json.loads((B.OUT / "ids_meta.json").read_text())["chars"]["ntrex"]
    even = np.zeros((1, C.shape[1]))
    even[0, ::2] = 1
    Dw, Dk, half, nll, tok, fam, rows = {}, {}, {}, {}, {}, {}, []
    for p in sorted(pathlib.Path(sys.argv[1]).glob("*/meta.json")):
        n = p.parent.name.rsplit(".", 1)[0]
        m = A.Model(B.OUT / "data" / p.parent.name)
        fam[n] = m.family
        S = {}
        for x in ("eng", *B.LANGS):
            w = {}
            for r in csv.DictReader(open(p.parent / f"ntrexwq_{x}.csv")):
                w.setdefault(int(r["scheme"][1:]), []).append((float(r["kl_sum"]), int(r["n"])))
            S[x] = {k: np.array(v, float).T for k, v in w.items()}
            y = [S[x][L][0].sum() / S[x][L][1].sum() for L in GRID]
            assert all(np.diff(y) < 0), (n, x, y)
        kl = lambda x, c: np.stack([(c @ S[x][L][0]) / (c @ S[x][L][1]) for L in GRID], -1)
        dw = lambda x, c: np.clip(A.b_at(kl("eng", c)[:, 2], np.log2(GRID), np.log(kl(x, c)))[0] - 4, -1, 2)
        e = m.S["ntrex", "a", "eng", "", "u16"]
        for x in B.LANGS:
            Dw.setdefault(n, {})[x], Dk.setdefault(n, {})[x] = dw(x, C), B.delta16(m, "ntrex", x, C)[0]
            half.setdefault(n, {})[x] = (float(dw(x, even)[0]), float(B.delta16(m, "ntrex", x, 1 - even)[0][0]), float(dw(x, 1 - even)[0]), float(B.delta16(m, "ntrex", x, even)[0][0]))
            s = m.S["ntrex", "a", x, "", "u16"]
            lc = lambda k: np.log(s[A.SUMS.index(k)].sum() / sum(ch[x])) - np.log(e[A.SUMS.index(k)].sum() / sum(ch["eng"]))
            nll.setdefault(n, {})[x], tok.setdefault(n, {})[x] = lc("nfp"), lc("n")
            q, k = A.ci(Dw[n][x]), A.ci(Dk[n][x])
            rows.append([n, fam[n], x, *(f"{v[i]:.4f}" for v in (q, k) for i in ("point", "lo", "hi")), f"{kl('eng', np.ones((1, C.shape[1])))[0, 2]:.6g}"])
    A.write_csv(B.OUT / "weights.csv", ["model", "family", "lang", "delta_weights", "lo", "hi", "delta_cache", "cache_lo", "cache_hi", "kl_eng_w16"], rows)
    ms = sorted(Dw)
    T = lambda D: np.stack([[D[m][x] for x in B.LANGS] for m in ms])
    o = order(T(Dw), T(Dk))
    slope = B.d6(Dw, nll, tok, fam, set())
    a, b = T(Dw)[:, :, 0], T(Dk)[:, :, 0]
    res = lambda v: v - v.mean(1, keepdims=True) - v.mean(0, keepdims=True) + v.mean()
    h = np.array([[half[m][x] for x in B.LANGS] for m in ms])
    split = float(np.mean([corr(h[:, :, i], h[:, :, i + 1]).mean() for i in (0, 2)]))
    V = dict(models=ms, order=o, slope=slope, verdict=verdict(o, slope), r_without_language_means=float(corr(res(a).ravel(), res(b).ravel())), r_different_windows=split,
             levels_over_families=levels({"weights": T(Dw), "cache": T(Dk), "cache_minus_weights": T(Dk) - T(Dw)}), level_weights=A.ci(T(Dw).mean((0, 1))), level_cache=A.ci(T(Dk).mean((0, 1))), level_ukr={k: A.ci(np.mean([D[m]["ukr"] for m in ms], 0)) for k, D in (("weights", Dw), ("cache", Dk))})
    (B.OUT / "weights.json").write_text(json.dumps(V, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in V.items() if k != "slope"}, ensure_ascii=False, indent=1), "slope", slope["nll"], slope["without_family"], slope.get("with_language", {}).get("nll"))


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else siblings_cache() if sys.argv[1:] == ["siblings", "cache"] else siblings(*sys.argv[2:4]) if sys.argv[1] == "siblings" else main()
