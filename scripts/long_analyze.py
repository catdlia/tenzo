#!/usr/bin/env python3
"""Verdicts L1, L2 and the arm decomposition from blocks.csv (results/2026-12-22_long/PLAN.md, part 1).

    python scripts/long_analyze.py results/2026-12-22_long/data/*/blocks.csv --out results/2026-12-22_long
    python scripts/long_analyze.py --selftest
"""
import argparse
import csv
import json
import pathlib
import sys

import numpy as np

LANGS = ("ukr", "pol", "ces", "deu")
ARMS = ("A256", "A512", "A1024", "A2048", "A4096", "F4096", "P4096")
LV = ("u8", "u16", "u32")
BITS = np.array([3.0, 4.0, 5.0])
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}
NB = 10000


def load(paths, n_win):
    """{model: {(lang, arm, scheme): [windows, (kl, n, lp_fp, ent)]}}; only windows < n_win present for every cell."""
    D = {}
    for p in paths:
        cells = {}
        for r in csv.DictReader(open(p)):
            if int(r["window"]) < n_win:
                cells.setdefault((r["lang"], r["arm"], r["scheme"]), {})[int(r["window"])] = [float(r[k]) for k in ("kl_sum", "n", "lp_fp_sum", "ent_sum")]
                model = r["model"]
        common = sorted(set.intersection(*(set(v) for v in cells.values())))
        D[model] = ({k: np.array([v[w] for w in common]) for k, v in cells.items()}, common)
    return D


def bits_at(target, y):
    """Bits where the piecewise linear ln KL(b), y [..., 3], reaches ln target; the end segments are extended."""
    t = np.log(target)
    s1, s2 = y[..., 1] - y[..., 0], y[..., 2] - y[..., 1]
    return np.where(t >= y[..., 1], BITS[0] + (t - y[..., 0]) / s1, BITS[1] + (t - y[..., 1]) / s2)


def stats(C, idx, same_text=False):
    """idx [B, W] window numbers -> {('delta', lang, arm): [B], ('lnkl', lang, arm): [B]}"""
    def kl(lang, arm, s):
        a = C[lang, arm, s]
        return a[idx, 0].sum(1) / a[idx, 1].sum(1)
    out = {}
    for arm in ARMS:
        en = kl("eng", arm, "u16")
        out["lnkl", "eng", arm] = np.log(en)
        for x in LANGS:
            y = np.stack([np.log(kl(x, arm, s)) for s in LV], -1)
            tgt = en
            if same_text:
                tgt = en * C["eng", arm, "u16"][idx, 1].sum(1) / C[x, arm, "u16"][idx, 1].sum(1)
            out["delta", x, arm] = bits_at(tgt, y) - 4.0
            out["lnkl", x, arm] = y[..., 1]
    return out


def t_int(v):
    v = np.asarray(v, float)
    m, h = v.mean(), T975[len(v) - 1] * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.inf
    return dict(mean=float(m), lo=float(m - h), hi=float(m + h), n=len(v))


def verdict_l1(i):
    v = "refuted" if i["hi"] < 0.10 else "confirmed" if i["lo"] > 0 and i["mean"] >= 0.10 else "undetermined"
    return v if i["n"] >= 4 else v + " (interim)"


def verdict_l2(per_lang):
    v = "refuted" if any(i["hi"] < np.log(1.1) for i in per_lang.values()) else "confirmed" if all(i["lo"] > 0 for i in per_lang.values()) else "undetermined"
    return v if min(i["n"] for i in per_lang.values()) >= 4 else v + " (interim)"


PARTS = {"total": ("A4096", "A256"), "position": ("P4096", "A256"), "extra_entries": ("F4096", "P4096"), "own_context": ("A4096", "F4096")}


def analyze(D, seed=0):
    res = dict(models={}, windows={m: len(c[1]) for m, c in D.items()})
    pt = {}
    for m, (C, common) in D.items():
        W = len(common)
        rng = np.random.default_rng(seed)
        idx = np.concatenate([np.arange(W)[None], rng.integers(0, W, (NB, W))])
        s, st = stats(C, idx), stats(C, idx, True)
        q = lambda v: [float(v[0]), *map(float, np.percentile(v[1:], [2.5, 97.5]))]
        mean = lambda S, a, b: np.mean([S["delta", x, a] - S["delta", x, b] for x in LANGS], 0)
        r = dict(delta={x: {a: q(s["delta", x, a]) for a in ARMS} for x in LANGS}, delta_same_text={x: {a: q(st["delta", x, a]) for a in ARMS} for x in LANGS},
                 lnkl={x: {a: float(s["lnkl", x, a][0]) for a in ARMS} for x in ("eng",) + LANGS},
                 change={k: q(mean(s, *ab)) for k, ab in PARTS.items()}, change_same_text={k: q(mean(st, *ab)) for k, ab in PARTS.items()},
                 lnkl_change={x: {k: q(s["lnkl", x, a] - s["lnkl", x, b]) for k, (a, b) in PARTS.items()} for x in ("eng",) + LANGS})
        r["fp"] = {x: {a: [float(-C[x, a, "u16"][:, 2].sum() / C[x, a, "u16"][:, 1].sum()), float(C[x, a, "u16"][:, 3].sum() / C[x, a, "u16"][:, 1].sum())] for a in ARMS} for x in ("eng",) + LANGS}
        r["monotone"] = all((np.array([C[x, a, l][:, 0].sum() for l in LV])[:-1] > np.array([C[x, a, l][:, 0].sum() for l in LV])[1:]).all() for x in ("eng",) + LANGS for a in ARMS)
        res["models"][m] = pt[m] = r
    ms = list(pt)
    if len(ms) > 1:
        res["L1"] = {k: t_int([pt[m]["change"][k][0] for m in ms]) for k in PARTS}
        res["L1_same_text"] = {k: t_int([pt[m]["change_same_text"][k][0] for m in ms]) for k in PARTS}
        res["L2"] = {x: {k: t_int([pt[m]["lnkl_change"][x][k][0] for m in ms]) for k in PARTS} for x in ("eng",) + LANGS}
        res["verdict"] = dict(L1=verdict_l1(res["L1"]["total"]), L2=verdict_l2({x: v["total"] for x, v in res["L2"].items()}))
    return res


def selftest():
    rng = np.random.default_rng(1)
    def fake(d_total, growth):
        C = {}
        for x in ("eng",) + LANGS:
            base = rng.lognormal(0, 0.4, 24)
            for a in ARMS:
                long = a in ("A4096", "F4096")
                d = 0.0 if x == "eng" else 0.3 + d_total * long
                for l, b in zip(LV, BITS):
                    n = np.full(24, 200.0 if x == "eng" else 300.0)
                    C[x, a, l] = np.stack([base * n * np.exp(-2 * np.log(2) * (b - 4 - d) - 5 + growth * long), n, -2 * n, 2 * n], 1)
        return C, list(range(24))
    r = analyze({f"m{i}": fake(0.2, 0.3) for i in range(5)})
    x = r["models"]["m0"]
    # documents weigh differently per language here, so delta is checked up to that common factor, its change exactly
    assert abs(x["change"]["total"][0] - 0.2) < 1e-9 and abs(x["change"]["position"][0]) < 1e-9 and abs(x["change"]["extra_entries"][0] - 0.2) < 1e-9
    assert abs(x["lnkl_change"]["eng"]["total"][0] - 0.3) < 1e-9 and r["verdict"] == dict(L1="confirmed", L2="confirmed")
    assert abs(x["delta_same_text"]["ukr"]["A256"][0] - x["delta"]["ukr"]["A256"][0] - np.log2(1.5) / 2) < 1e-9
    r = analyze({f"m{i}": fake(0.0, 0.0) for i in range(5)})
    assert r["verdict"] == dict(L1="refuted", L2="refuted")
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="*")
    ap.add_argument("--windows", type=int, default=24)
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    r = analyze(load(a.csv, a.windows))
    if a.out:
        (pathlib.Path(a.out) / "part1.json").write_text(json.dumps(r, indent=1) + "\n")
    for m, x in r["models"].items():
        print(m, "windows", r["windows"][m], "monotone", x["monotone"])
        for l in LANGS:
            print("  delta", l, " ".join(f"{a}:{x['delta'][l][a][0]:+.2f}" for a in ARMS), "| same text", " ".join(f"{a}:{x['delta_same_text'][l][a][0]:+.2f}" for a in ("A256", "A4096")))
        print("  KL16 growth", {l: round(float(np.exp(v["total"][0])), 2) for l, v in x["lnkl_change"].items()}, "| change of delta", {k: [round(z, 3) for z in v] for k, v in x["change"].items()})
    print(json.dumps({k: r[k] for k in ("L1", "L1_same_text", "verdict") if k in r}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
