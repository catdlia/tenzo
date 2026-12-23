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
LV = ("u8", "u16", "u32", "u64")
BITS = np.array([3.0, 4.0, 5.0, 6.0])
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365}
NB = 10000


def load(paths, n_win):
    """{model: {(lang, arm, scheme): [windows, (kl, n, lp_fp, ent)]}}; only windows < n_win present for every cell."""
    D = {}
    for p in paths:
        cells = {}
        for r in csv.DictReader(open(p)):
            if int(r["window"]) < n_win:
                cells.setdefault((r["lang"], r["arm"], r["scheme"]), {})[int(r["window"])] = [float(r[k]) for k in ("kl_sum", "n", "lp_fp_sum", "ent_sum", "context_tokens")]
                model = r["model"]
        common = sorted(set.intersection(*(set(v) for v in cells.values())))
        D[model] = ({k: np.array([v[w] for w in common]) for k, v in cells.items()}, common)
    return D


def bits_at(target, y):
    """Bits where the piecewise linear ln KL(b), y [..., 4] (falling), reaches ln target; the end segments are extended."""
    t = np.log(target)
    i = np.clip((t[..., None] < y).sum(-1) - 1, 0, len(BITS) - 2)[..., None]
    y0, y1 = np.take_along_axis(y, i, -1)[..., 0], np.take_along_axis(y, i + 1, -1)[..., 0]
    return BITS[i[..., 0]] + (t - y0) / (y1 - y0)


def arms(C):
    """Arms that were measured: A512 and A2048 may be dropped for time (PLAN, section 5)."""
    return [a for a in ARMS if ("eng", a, "u16") in C]


def stats(C, idx, same_text=False):
    """idx [B, W] window numbers -> {('delta', lang, arm): [B], ('lnkl', lang, arm): [B]}"""
    def kl(lang, arm, s):
        a = C[lang, arm, s]
        return a[idx, 0].sum(1) / a[idx, 1].sum(1)
    out, have = {}, arms(C)
    A = [a for a in have if a in ARMS[:5]]
    for arm in have:
        en = kl("eng", arm, "u16")
        out["lnkl", "eng", arm] = np.log(en)
        for x in LANGS:
            y = np.stack([np.log(kl(x, arm, s)) for s in LV], -1)
            tgt = en
            if same_text:
                tgt = en * C["eng", arm, "u16"][idx, 1].sum(1) / C[x, arm, "u16"][idx, 1].sum(1)
            out["delta", x, arm] = bits_at(tgt, y) - 4.0
            out["lnkl", x, arm] = y[..., 1]
    if not same_text:                    # D1T (L-A1.3): change of delta between two equal numbers of context tokens
        lt = {x: np.log2([C[x, a, "u16"][:, 4].mean() for a in A]) for x in ("eng",) + LANGS}
        cur = {x: np.stack([np.stack([np.log(kl(x, a, s)) for s in LV], -1) for a in A], 1) for x in ("eng",) + LANGS}     # [B, arm, level]

        def at(x, t):
            j = int(np.clip(np.searchsorted(lt[x], t) - 1, 0, len(A) - 2))
            w = (t - lt[x][j]) / (lt[x][j + 1] - lt[x][j])
            return cur[x][:, j] * (1 - w) + cur[x][:, j + 1] * w
        for x in LANGS:
            lo, hi = max(lt[x][0], lt["eng"][0]), min(lt[x][-1], lt["eng"][-1])
            d = [bits_at(np.exp(at("eng", t)[:, 1]), at(x, t)) - 4.0 for t in (lo, hi)]
            out["d1t", x], out["octaves", x] = d[1] - d[0], hi - lo
    return out


def t_int(v):
    v = np.asarray(v, float)
    m, h = v.mean(), T975[len(v) - 1] * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.inf
    return dict(mean=float(m), lo=float(m - h), hi=float(m + h), n=len(v))


def verdict_l1(i, doc):
    """i: t-interval over families; doc: interval of the bootstrap over documents with the families fixed (L-A1.2)."""
    v = "growth below 0.10 bit" if i["hi"] < 0.10 else "confirmed" if i["lo"] > 0 and i["mean"] >= 0.10 and doc[1] > 0 else "undetermined"
    return v if i["n"] >= 4 else v + " (interim)"


def lang_l2(i):
    return "falls" if i["hi"] < 0 else "no growth of 10 %" if i["hi"] < np.log(1.1) else "grows" if i["lo"] > 0 else "undetermined"


def verdict_l2(per_lang):
    each = {x: lang_l2(i) for x, i in per_lang.items()}
    bad = [x for x, i in per_lang.items() if i["hi"] < np.log(1.1)]
    v = "not for every language: " + ", ".join(bad) if bad else "confirmed" if all(i["lo"] > 0 for i in per_lang.values()) else "undetermined"
    return dict(verdict=v if min(i["n"] for i in per_lang.values()) >= 4 else v + " (interim)", languages=each)


PARTS = {"total": ("A4096", "A256"), "position": ("P4096", "A256"), "extra_entries": ("F4096", "P4096"), "own_context": ("A4096", "F4096")}


def analyze(D, seed=0):
    res = dict(models={}, windows={m: len(c[1]) for m, c in D.items()})
    pt, boots, boots_t = {}, {}, {}
    everywhere = sorted(set.intersection(*(set(c[1]) for c in D.values())))
    res["windows_common"] = len(everywhere)
    for m, (C, common) in D.items():
        keep = [common.index(w) for w in everywhere]      # the same documents, hence the same resamples, in every family
        C, W = {k: v[keep] for k, v in C.items()}, len(everywhere)
        rng = np.random.default_rng(seed)
        idx = np.concatenate([np.arange(W)[None], rng.integers(0, W, (NB, W))])
        s, st = stats(C, idx), stats(C, idx, True)
        q = lambda v: [float(v[0]), *map(float, np.percentile(v[1:], [2.5, 97.5]))]
        mean = lambda S, a, b: np.mean([S["delta", x, a] - S["delta", x, b] for x in LANGS], 0)
        r = dict(delta={x: {a: q(s["delta", x, a]) for a in arms(C)} for x in LANGS}, delta_same_text={x: {a: q(st["delta", x, a]) for a in arms(C)} for x in LANGS},
                 lnkl={x: {a: float(s["lnkl", x, a][0]) for a in arms(C)} for x in ("eng",) + LANGS},
                 change={k: q(mean(s, *ab)) for k, ab in PARTS.items()}, change_same_text={k: q(mean(st, *ab)) for k, ab in PARTS.items()},
                 lnkl_change={x: {k: q(s["lnkl", x, a] - s["lnkl", x, b]) for k, (a, b) in PARTS.items()} for x in ("eng",) + LANGS})
        r["fp"] = {x: {a: [float(-C[x, a, "u16"][:, 2].sum() / C[x, a, "u16"][:, 1].sum()), float(C[x, a, "u16"][:, 3].sum() / C[x, a, "u16"][:, 1].sum())] for a in arms(C)} for x in ("eng",) + LANGS}
        boots[m], boots_t[m] = mean(s, "A4096", "A256"), np.mean([s["d1t", x] for x in LANGS], 0)
        r["d1t"], r["d1t_octaves"] = q(boots_t[m]), {x: round(float(s["octaves", x]), 2) for x in LANGS}
        r["extrapolated"] = float(np.mean([not -1 <= s["delta", x, a][0] <= 2 for x in LANGS for a in arms(C)]))
        r["monotone"] = all((np.array([C[x, a, l][:, 0].sum() for l in LV])[:-1] > np.array([C[x, a, l][:, 0].sum() for l in LV])[1:]).all() for x in ("eng",) + LANGS for a in arms(C))
        res["models"][m] = pt[m] = r
    ms = list(pt)
    if len(ms) > 1:
        res["L1"] = {k: t_int([pt[m]["change"][k][0] for m in ms]) for k in PARTS}
        res["L1_same_text"] = {k: t_int([pt[m]["change_same_text"][k][0] for m in ms]) for k in PARTS}
        res["L2"] = {x: {k: t_int([pt[m]["lnkl_change"][x][k][0] for m in ms]) for k in PARTS} for x in ("eng",) + LANGS}
        ci = lambda S, mm: (lambda v: [float(v[0]), *map(float, np.percentile(v[1:], [2.5, 97.5]))])(np.mean([S[m] for m in mm], 0))
        res["L1_documents"], res["D1T"], res["D1T_documents"] = ci(boots, ms), t_int([pt[m]["d1t"][0] for m in ms]), ci(boots_t, ms)
        res["verdict"] = dict(L1=verdict_l1(res["L1"]["total"], res["L1_documents"]), L2=verdict_l2({x: v["total"] for x, v in res["L2"].items()}))
        ng = [m for m in ms if not m.startswith("gemma-3")]
        if 1 < len(ng) < len(ms):
            res["verdict"]["L1_without_gemma3"] = verdict_l1(t_int([pt[m]["change"]["total"][0] for m in ng]), ci(boots, ng))
            res["verdict"]["L2_without_gemma3"] = verdict_l2({x: t_int([pt[m]["lnkl_change"][x]["total"][0] for m in ng]) for x in ("eng",) + LANGS})
    return res


def selftest():
    rng = np.random.default_rng(1)
    T = dict(A256=256, A512=512, A1024=1024, A2048=2048, A4096=4096, F4096=4096, P4096=256)

    def fake(d_total, growth, per_octave=0.0):
        """KL = exp(... + per_octave * log2 tokens); the languages other than English have twice the tokens."""
        C = {}
        for x in ("eng",) + LANGS:
            base = rng.lognormal(0, 0.4, 24)
            for a in ARMS:
                long = a in ("A4096", "F4096")
                d = 0.0 if x == "eng" else 0.3 + d_total * long
                tok = T[a] * (1.0 if x == "eng" else 2.0)
                for l, b in zip(LV, BITS):
                    n = np.full(24, 200.0 if x == "eng" else 300.0)
                    C[x, a, l] = np.stack([base * n * np.exp(-2 * np.log(2) * (b - 4 - d) - 5 + growth * long + per_octave * np.log2(tok / 256) ** 2), n, -2 * n, 2 * n, np.full(24, tok)], 1)
        return C, list(range(24))
    r = analyze({f"m{i}": fake(0.2, 0.3) for i in range(5)})
    x = r["models"]["m0"]
    # documents weigh differently per language here, so delta is checked up to that common factor, its change exactly
    assert abs(x["change"]["total"][0] - 0.2) < 1e-9 and abs(x["change"]["position"][0]) < 1e-9 and abs(x["change"]["extra_entries"][0] - 0.2) < 1e-9
    assert abs(x["lnkl_change"]["eng"]["total"][0] - 0.3) < 1e-9 and r["verdict"]["L1"] == "confirmed" and r["verdict"]["L2"]["verdict"] == "confirmed"
    assert abs(x["delta_same_text"]["ukr"]["A256"][0] - x["delta"]["ukr"]["A256"][0] - np.log2(1.5) / 2) < 1e-9
    r = analyze({f"m{i}": fake(0.0, 0.0) for i in range(5)})
    assert r["verdict"]["L1"] == "growth below 0.10 bit" and r["verdict"]["L2"]["verdict"].startswith("not for every") and abs(r["D1T"]["mean"]) < 1e-9
    # one law of KL against tokens for all languages: delta at equal content grows, at equal tokens it does not
    r = analyze({f"m{i}": fake(0.0, 0.0, 0.05) for i in range(5)})
    assert r["L1"]["total"]["mean"] > 0.2 and abs(r["D1T"]["mean"]) < 1e-9, (r["L1"]["total"], r["D1T"])
    C, w = fake(0.2, 0.3)
    r = analyze({"m": ({k: v for k, v in C.items() if k[1] not in ("A512", "A2048")}, w)})
    assert abs(r["models"]["m"]["change"]["total"][0] - 0.2) < 1e-9 and "A512" not in r["models"]["m"]["delta"]["ukr"]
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
            print("  delta", l, " ".join(f"{a}:{x['delta'][l][a][0]:+.2f}" for a in x["delta"]["ukr"]), "| same text", " ".join(f"{a}:{x['delta_same_text'][l][a][0]:+.2f}" for a in ("A256", "A4096")))
        print("  KL16 growth", {l: round(float(np.exp(v["total"][0])), 2) for l, v in x["lnkl_change"].items()}, "| change of delta", {k: [round(z, 3) for z in v] for k, v in x["change"].items()})
    print(json.dumps({k: r[k] for k in ("L1", "L1_documents", "D1T", "D1T_documents", "L1_same_text", "verdict") if k in r}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
