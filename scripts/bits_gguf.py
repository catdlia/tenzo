#!/usr/bin/env python3
"""Amendment D-A7: do the real llama.cpp weight formats order the languages of a model as the compression of the cache does?

    python scripts/bits_gguf.py GGUF_DIR [cuda|cpu]    GGUF_DIR: output of scripts/gguf_kl.py (<model>.<device>/); writes results/2026-12-22_support/{gguf.csv, gguf.json}
    python scripts/bits_gguf.py second GGUF_DIR        amendment D-A9: six other families, their own verdict; writes gguf_second.{csv,json}
    python scripts/bits_gguf.py all GGUF_DIR           both sets together, a description; writes gguf_all.{csv,json}
    python scripts/bits_gguf.py selftest [second]      the rule on synthetic window sums with a known answer

Written and committed before any number of this experiment. The verdict needs all six models on one device; fewer are only described.
"""
import csv
import json
import pathlib
import sys

import numpy as np

import bits_analyze as A
import bits_gain as G
import bits_support as B
import bits_weights as W
from gguf_kl import FORMATS, SECOND, SIX

MAIN = "Q4_K_M"
KEYS = ("eng", *B.LANGS)
PRECISION = {"tinyllama-1.1b": "fp32", "olmo-2-1b": "fp32"}


def half_log(num, den):
    """1/2 log2 of a ratio of KL per token: about the extra bits, clipped as delta is."""
    return np.clip(0.5 * np.log2(num / den), -1, 2)


def verdict(o, slope, cross):
    if o["hi"] < 0.5 or slope["nll"]["hi"] * np.log(2) < 0.05:
        return "спростовано"
    ok = (o["lo"] > 0.5 and sum(v > 0 for v in o["spearman"]) >= 5 and slope["nll"]["lo"] > 0 and min(slope["without_family"].values()) > 0 and cross > 0.5)
    return "підтверджено" if ok else "невизначено"


def verdict_second(o, slope, cross):
    """D-A9: the order alone. The slope is printed and decides nothing: these families are where the dependence on NLL was first seen."""
    if o["hi"] < 0.5:
        return "спростовано"
    return "підтверджено" if o["lo"] > 0.5 and sum(v > 0 for v in o["spearman"]) >= 5 and cross > 0.5 else "невизначено"


def r_difference(a, b, k, seed=B.SEED + 6):
    """Mean over models of r(a, k) - r(b, k), the same models and windows in every draw."""
    f = lambda v: W.corr(np.moveaxis(v, 1, -1), np.moveaxis(k, 1, -1))
    d = f(a) - f(b)
    n, nd = d.shape
    pick = np.random.default_rng(seed).integers(0, n, (nd - 1, n))
    lo, hi = np.nanpercentile(d[pick, np.arange(1, nd)[:, None]].mean(-1), [2.5, 97.5])
    return dict(point=float(d[:, 0].mean()), lo=float(lo), hi=float(hi))


def read(root, dev):
    """{model: ({lang: {format: [kl per window, n per window]}}, meta)}, only the models whose gates passed."""
    out = {}
    for p in sorted(pathlib.Path(root).glob(f"*.{dev}/meta.json")):
        m = json.loads(p.read_text())
        if not m["gates"]["pass"]:
            print(f"GATE FAILED, not counted: {p.parent.name}", json.dumps(m["gates"]))
            continue
        S = {}
        for x in KEYS:
            w = {}
            for r in csv.DictReader(open(p.parent / f"ntrexgguf_{x}.csv")):
                w.setdefault(r["scheme"], []).append((float(r["kl_sum"]), int(r["n"])))
            S[x] = {k: np.array(w[k], float).T for k in FORMATS}
            assert all(v.shape[1] == 32 for v in S[x].values()), (p, x)
        out[p.parent.name.rsplit(".", 1)[0]] = S, m
    return out


def analyse(data, models, C, noise=None, say=print, six=SIX, rule=verdict, seen=B.SEEN_FAMILY_OF):
    """data: read(); models: {name: A.Model}; noise: {model: {lang: draws}} of the equal-noise control."""
    ch = json.loads((B.OUT / "ids_meta.json").read_text())["chars"]["ntrex"]
    even = np.zeros((1, C.shape[1]))
    even[0, ::2] = 1
    mean = lambda s, c: (c @ s[0]) / (c @ s[1])
    ms, rows = sorted(data), []
    D, cache, cache_half, cross, nll, tok, fam = {q: {} for q in FORMATS}, {}, {}, {}, {}, {}, {}
    bpw_delta = {}
    for n in ms:
        S, meta = data[n]
        m = models[n]
        fam[n] = m.family
        e = m.S["ntrex", "a", "eng", "", "u16"]
        k_, n_ = A.SUMS.index("kl"), A.SUMS.index("n")
        bits = np.array([meta["formats"][q]["bits_per_weight"] for q in FORMATS])[::-1]
        for x in B.LANGS:
            s = m.S["ntrex", "a", x, "", "u16"]
            dg = lambda q, c: half_log(mean(S[x][q], c), mean(S["eng"][q], c))
            for q in FORMATS:
                D[q].setdefault(n, {})[x] = dg(q, C)
            cache.setdefault(n, {})[x] = B.delta16(m, "ntrex", x, C)[0]
            cache_half.setdefault(n, {})[x] = half_log((C @ s[k_]) / (C @ s[n_]), (C @ e[k_]) / (C @ e[n_]))
            cross.setdefault(n, {})[x] = [float(v[0]) for v in (dg(MAIN, even), B.delta16(m, "ntrex", x, 1 - even)[0], dg(MAIN, 1 - even), B.delta16(m, "ntrex", x, even)[0])]
            curve = np.log(np.stack([mean(S[x][q], C) for q in FORMATS[::-1]], -1))
            bpw_delta.setdefault(n, {})[x] = np.clip(A.b_at(mean(S["eng"][MAIN], C), bits, curve)[0] - meta["formats"][MAIN]["bits_per_weight"], -1, 2)
            lc = lambda k: np.log(s[A.SUMS.index(k)].sum() / sum(ch[x])) - np.log(e[A.SUMS.index(k)].sum() / sum(ch["eng"]))
            nll.setdefault(n, {})[x], tok.setdefault(n, {})[x] = lc("nfp"), lc("n")
            for part, v in [*((q, D[q][n][x]) for q in FORMATS), ("bits_per_weight", bpw_delta[n][x]), ("cache", cache[n][x]), ("cache_half_log", cache_half[n][x])]:
                c = A.ci(v)
                rows.append([n, fam[n], x, part, *(f"{c[i]:.4f}" for i in ("point", "lo", "hi"))])
    T = lambda d: np.stack([[d[m][x] for x in B.LANGS] for m in ms])
    K, M = T(cache), T(D[MAIN])
    o = W.order(M, K)
    h = np.array([[cross[m][x] for x in B.LANGS] for m in ms])
    cr = float(np.mean([W.corr(h[:, :, i], h[:, :, i + 1]).mean() for i in (0, 2)]))
    res = lambda v: v - v.mean(1, keepdims=True) - v.mean(0, keepdims=True) + v.mean()
    slope = B.d6(D[MAIN], nll, tok, fam, set(), seen)
    V = dict(models=ms, main=MAIN, tied={m: data[m][1]["formats"][MAIN]["tied"] for m in ms}, order=o, r_different_windows=cr, slope=slope,
             verdict=rule(o, slope, cr) if set(ms) == set(six) else f"вердикту немає: {len(ms)} моделей із 6",
             r_without_language_means=float(W.corr(res(M[:, :, 0]).ravel(), res(K[:, :, 0]).ravel())),
             by_format={q: dict(order=W.order(T(D[q]), K), level=W.levels({"f": T(D[q])})["f"]) for q in FORMATS},
             r_without_language={m: {x: float(W.corr(np.delete(M[i, :, 0], j), np.delete(K[i, :, 0], j))) for j, x in enumerate(B.LANGS)} for i, m in enumerate(ms)},  # description; the forecast of 23.12
             bits_per_weight=dict(order=W.order(T(bpw_delta), K), level=W.levels({"f": T(bpw_delta)})["f"]),
             levels={k: v for k, v in W.levels({"format": M, "cache_half_log": T(cache_half)}).items()})
    if noise and set(ms) <= set(noise):
        N = T(noise)
        V["against_equal_noise"] = dict(r_noise_cache=W.order(N, K), r_format_minus_r_noise=r_difference(M, N, K), r_format_noise=W.order(M, N))
    f = lambda q: "{point:+.2f} [{lo:+.2f}, {hi:+.2f}]".format(**q)
    say("models", ms, "| verdict:", V["verdict"])
    say("r(format, cache)", f(o), "by model", [round(v, 2) for v in o["by_model"]], "spearman", [round(v, 2) for v in o["spearman"]], "| different windows", round(cr, 2), "| without language means", round(V["r_without_language_means"], 2))
    if slope:
        say("slope", f(slope["nll"]), "without a family", {k: round(v, 2) for k, v in slope["without_family"].items()})
    for q in FORMATS:
        say(f"  {q:7s} r {f(V['by_format'][q]['order'])} level {f(V['by_format'][q]['level'])}")
    say("  bits per weight: r", f(V["bits_per_weight"]["order"]), "level", f(V["bits_per_weight"]["level"]), "| levels", {k: f(v) for k, v in V["levels"].items()})
    say("  r without one language", {m: {x: round(v, 2) for x, v in d.items()} for m, d in V["r_without_language"].items()})
    if "against_equal_noise" in V:
        say("  r of the format minus r of equal noise", f(V["against_equal_noise"]["r_format_minus_r_noise"]))
    return V, rows


def windows():
    rng = np.random.default_rng(B.SEED)
    A.draws(rng)
    return A.draws(rng)                                                  # the NTREX draws of bits_support.py


def cache_models(names):
    where = lambda n: next(p for r in (B.OUT, A.RES) for p in [r / "data" / f"{n}.{PRECISION.get(n, 'legacy32')}"] if p.is_dir())
    return {n: A.Model(where(n)) for n in names}


def selftest(six=SIX, **kw):
    """Window sums built from the real cache windows of the six models: the same order must be confirmed, a shuffled one must not."""
    C, models = windows()[:2001], cache_models(six)
    k_, n_ = A.SUMS.index("kl"), A.SUMS.index("n")
    rng = np.random.default_rng(1)
    count = {}
    for tag, runs in (("same", 5), ("shuffled", 40)):
        for _ in range(runs):
            data = {}
            for n, m in models.items():
                names = list(KEYS)
                src = dict(zip(names, ["eng", *(rng.permutation(B.LANGS) if tag == "shuffled" else B.LANGS)]))
                S = {}
                for x in names:
                    own, s = m.S["ntrex", "a", x, "", "u16"], m.S["ntrex", "a", src[x], "", "u16"]
                    per = s[k_].sum() / s[n_].sum() * own[n_] * rng.lognormal(0, 0.15, own.shape[1])
                    S[x] = {q: np.stack([per * 4.0 ** (i - 3), own[n_]]) for i, q in enumerate(FORMATS)}
                data[n] = S, dict(formats={q: dict(bits_per_weight=8.0 - i, tied=False) for i, q in enumerate(FORMATS)})
            V, _ = analyse(data, models, C, say=lambda *a: None, six=six, **kw)
            count[tag, V["verdict"]] = count.get((tag, V["verdict"]), 0) + 1
            if tag == "same":
                lev = V["levels"]
                assert abs(lev["format"]["point"] - lev["cache_half_log"]["point"]) < 0.05, lev
    print(count)
    assert count.get(("same", "підтверджено"), 0) == 5 and count.get(("shuffled", "підтверджено"), 0) <= 1


def main(root, dev="cuda", name="gguf", **kw):
    data = read(root, dev)
    data = {n: v for n, v in data.items() if n in kw.get("six", SIX)}
    if not data:
        raise SystemExit("no model with passed gates")
    C, models = windows(), cache_models(data)
    noise = {n: G.equal_noise(p, models[n], C) for n in data for p in (B.OUT / "iso").glob(f"{n}.*") if p.is_dir()}
    V, rows = analyse(data, models, C, noise, **kw)
    V["device"] = dev
    A.write_csv(B.OUT / f"{name}.csv", ["model", "family", "lang", "part", "value", "lo", "hi"], rows)
    (B.OUT / f"{name}.json").write_text(json.dumps(V, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    second = dict(six=SECOND, rule=verdict_second, seen=())
    if sys.argv[1] == "selftest":
        selftest(**(second if "second" in sys.argv else {}))
    elif sys.argv[1] == "second":
        main(sys.argv[2], name="gguf_second", **second)
    elif sys.argv[1] == "all":                                           # D-A7 and D-A9 together: description only
        main(sys.argv[2], name="gguf_all", six=SIX + SECOND, rule=lambda *_: "опис, без вердикту", seen=())
    else:
        main(*sys.argv[1:3])
