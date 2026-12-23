#!/usr/bin/env python3
"""Amendment D-A5: where delta comes from. KL per token = (relative error of the last hidden state) x (KL per unit of that error).

    python scripts/bits_gain.py [ISO_DIR]    writes results/2026-12-22_support/{gain.csv, gain.json}
ISO_DIR: bits/ of the kernel with --stage iso (equal noise on the last hidden state of every language, no cache error); its window sums are read from <model>/ntrexiso_<lang>.csv.
"""
import csv
import json
import pathlib
import sys

import numpy as np

import bits_analyze as A
import bits_support as B
import bits_weights as W

I = {k: A.SUMS.index(k) for k in ("kl", "dh", "n", "nfp")}
KEYS = ("eng", *B.LANGS)


def equal_noise(d, m, C):
    """{language: [draws]} extra bits when every language gets the same relative noise on its last hidden state (D-A5); d: a directory with ntrexiso_<lang>.csv."""
    S = {}
    for x in KEYS:
        w = {}
        for r in csv.DictReader(open(d / f"ntrexiso_{x}.csv")):
            w.setdefault(float(r["scheme"][3:]), []).append((float(r["kl_sum"]), int(r["n"])))
        S[x] = {k: np.array(v, float).T for k, v in w.items()}
    eps = sorted(S["eng"])
    bits = np.array([-0.5 * np.log2(k) for k in eps[::-1]])
    curve = lambda x: np.log(np.stack([(C @ S[x][k][0]) / (C @ S[x][k][1]) for k in eps[::-1]], -1))
    s = m.S["ntrex", "a", "eng", "", "u16"]
    at = -0.5 * np.log2((C @ s[I["dh"]]) / (C @ s[I["n"]]))               # the noise that English really gets at L=16
    ye = curve("eng")
    j = np.clip(np.searchsorted(bits, at) - 1, 0, len(bits) - 2)
    w0 = (at - bits[j]) / (bits[j + 1] - bits[j])
    r_ = np.arange(len(C))
    ref = np.exp(ye[r_, j] * (1 - w0) + ye[r_, j + 1] * w0)
    return {x: np.clip(A.b_at(ref, bits, curve(x))[0] - at, -1, 2) for x in B.LANGS}


def main():
    rng = np.random.default_rng(B.SEED)
    A.draws(rng)
    C = A.draws(rng)                                    # the NTREX draws of bits_support.py
    ch = json.loads((B.OUT / "ids_meta.json").read_text())["chars"]["ntrex"]
    pairs = [(r["base"], r["adapted"], r["lang"]) for r in csv.DictReader(open(B.OUT / "pairs.csv"))]
    ms = {}
    for d in sorted([*(A.RES / "data").glob("*/windows.csv"), *(B.OUT / "data").glob("*/windows.csv")]):
        if ".rot" not in d.parent.name and not (d.parent.name.startswith("olmo") and "legacy" in d.parent.name):
            m = A.Model(d.parent)
            if all(("ntrex", "a", x, "", "u16") in m.S for x in KEYS):
                ms[m.name] = m
    fam = {n: m.family for n, m in ms.items()}
    mean = lambda s, k: (C @ s[I[k]]) / (C @ s[I["n"]])
    D, nll, tok, rows = {}, {}, {}, []
    for n, m in ms.items():
        e = {u: m.S["ntrex", "a", "eng", "", u] for u in ("u8", "u16", "u64") if all(("ntrex", "a", x, "", u) in m.S for x in KEYS)}
        for x in B.LANGS:
            for u, se in e.items():
                s = m.S["ntrex", "a", x, "", u]
                t, h = (0.5 * np.log2(mean(s, k) / mean(se, k)) for k in ("kl", "dh"))
                for part, v in (("total", t), ("state_error", h), ("gain", t - h)):
                    D.setdefault((u, part), {}).setdefault(n, {})[x] = v
                    q = A.ci(v)
                    rows.append([n, m.family, x, u, part, *(f"{q[i]:.4f}" for i in ("point", "lo", "hi"))])
            lc = lambda k: np.log(s[I[k]].sum() / sum(ch[x])) - np.log(se[I[k]].sum() / sum(ch["eng"]))
            nll.setdefault(n, {})[x], tok.setdefault(n, {})[x] = lc("nfp"), lc("n")
    if sys.argv[1:]:
        for p in sorted(pathlib.Path(sys.argv[1]).glob("*/meta.json")):
            n = p.parent.name.rsplit(".", 1)[0]                # the names have dots of their own (granite-3.3-2b.legacy32)
            if n not in ms:
                raise SystemExit(f"{p.parent.name}: no windows.csv of this model")
            iso = equal_noise(p.parent, ms[n], C)
            for x in B.LANGS:
                v = iso[x]
                D.setdefault(("u16", "equal_noise"), {}).setdefault(n, {})[x] = v
                D.setdefault(("u16", "total_minus_equal_noise"), {}).setdefault(n, {})[x] = D["u16", "total"][n][x] - v
                q = A.ci(v)
                rows.append([n, fam[n], x, "u16", "equal_noise", *(f"{q[i]:.4f}" for i in ("point", "lo", "hi"))])
    A.write_csv(B.OUT / "gain.csv", ["model", "family", "lang", "scheme", "part", "value", "lo", "hi"], rows)
    f = lambda q: "{point:+.2f} [{lo:+.2f}, {hi:+.2f}]".format(**q)
    V = {}
    for (u, part), d in D.items():
        r = B.d6(d, nll, tok, fam, {p[1] for p in pairs})
        if r is None:
            continue
        lev = np.mean([[d[m][x] for x in B.LANGS] for m in r["by_model"]], (0, 1))
        uk = np.mean([d[m]["ukr"] for m in r["by_model"]], 0)
        V[f"{u} {part}"] = dict(slope=r["nll"], tokens=r["tokens"], slope_language_adjusted=r.get("with_language", {}).get("nll"), without_family=r["without_family"], level=A.ci(lev), level_ukr=A.ci(uk), models=r["models"])
        print(f"{u:4s} {part:24s} slope {f(r['nll'])} | with languages {f(r['with_language']['nll']) if 'with_language' in r else '—'} | level {f(A.ci(lev))} UK {f(A.ci(uk))} | {r['models']} models")
    if ("u16", "equal_noise") in D:                              # description after the data (paper, 22.12): the mean level hides the models
        N = D["u16", "equal_noise"]
        sel = sorted(N)
        T = lambda d: np.stack([[d[m][x] for x in B.LANGS] for m in sel])
        t, e = T(D["u16", "total"]), T(N)
        V["equal_noise by model"] = o = dict(models=sel, levels_over_families=W.levels({"cache": t, "noise": e, "cache_minus_noise": t - e}), order=W.order(t, e))
        print("level over families", {k: f(v) for k, v in o["levels_over_families"].items()}, "| mean r", f(o["order"]))
        for i, m in enumerate(sel):
            print(f"  {m:16s} level cache {o['levels_over_families']['cache']['by_model'][i]:+.2f} noise {o['levels_over_families']['noise']['by_model'][i]:+.2f} | r {o['order']['by_model'][i]:+.2f} spearman {o['order']['spearman'][i]:+.2f}")
    for b, a, l in pairs:
        if b in ms and a in ms:
            x = {v: k for k, v in B.CARD.items()}[l]
            o = {p: [float(D["u16", p][m][x][0]) for m in (b, a)] for p in ("total", "state_error", "gain")}
            V[f"pair {b} -> {a}"] = dict(lang=x, before_after=o)
            print("pair", b, "->", a, x, {k: [round(z, 2) for z in v] for k, v in o.items()})
    (B.OUT / "gain.json").write_text(json.dumps(V, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
