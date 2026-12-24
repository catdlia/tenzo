#!/usr/bin/env python3
"""Verdicts L3, L4 and the q8_0 statement from scores.csv of the main sets (results/2026-12-22_long/PLAN.md, part 2 with amendment L-A1).

    python scripts/long_needle_analyze.py DIR/<model>.main.<tokens> ... --mk-only MODEL,... --out results/2026-12-22_long/part2.json
    python scripts/long_needle_analyze.py --selftest
"""
import argparse
import csv
import json
import pathlib

import numpy as np

LANGS = ("en", "pl", "uk", "cs")
SLAVIC = ("pl", "uk", "cs")
NB = 10000


def load(d, col="official"):
    """{(lang, cond): (mk [ctx, 4], mv [ctx], none [ctx], gold_lp [ctx, 4])}"""
    A = {}
    for r in csv.DictReader(open(pathlib.Path(d) / "scores.csv")):
        if r["run"].startswith("repeat"):
            continue
        A.setdefault((r["lang"], r["run"].split("_", 1)[1]), {})[int(r["context"]), int(r["question"])] = (float(r[col]), float(r["gold_lp"]), int(r["gold_n"]))
    out = {}
    for k, v in A.items():
        n = max(c for c, _ in v) + 1
        g = lambda j, i: np.array([v[c, j][i] for c in range(n)])
        out[k] = (np.stack([g(j, 0) for j in range(4)], 1), g(4, 0), g(5, 0), np.stack([g(j, 1) / g(j, 2) for j in range(4)], 1))
    return out


def logit(x):
    return np.log((x + 0.005) / (1.005 - x))


def ci(v):
    return [float(v[0]), *map(float, np.percentile(v[1:], [2.5, 97.5]))]


def analyze(M, mk_only=(), seed=0):
    """M: {model: load(...)}. The bootstrap draws context numbers, the same for every language, condition and model."""
    n = {len(v[1]) for m in M.values() for v in m.values()}
    assert len(n) == 1, n
    n = n.pop()
    idx = np.concatenate([np.arange(n)[None], np.random.default_rng(seed).integers(0, n, (NB, n))])

    def acc(m, l, c, what="main"):
        mk, mv, no, lp = M[m][l, c]
        a, b = mk.mean(1)[idx].mean(1), mv[idx].mean(1)
        return {"main": a if m in mk_only else (a + b) / 2, "mk": a, "mv": b, "none": no[idx].mean(1), "lp": lp.mean(1)[idx].mean(1)}[what]

    conds = sorted(set.intersection(*({c for _, c in m} for m in M.values())) - {"f16"})
    res = dict(models=list(M), contexts=n, mk_only=list(mk_only), accuracy={}, polish_minus_english_f16={}, conditions={})
    for m in M:
        res["accuracy"][m] = {l: {c: {w: round(float(acc(m, l, c, w)[0]), 4) for w in ("main", "mk", "mv", "none", "lp")} for c in ["f16"] + conds} for l in LANGS}
        res["polish_minus_english_f16"][m] = ci(acc(m, "pl", "f16") - acc(m, "en", "f16"))
    for c in conds:
        r = res["conditions"][c] = {}
        drop = {(m, l, w): acc(m, l, "f16", w) - acc(m, l, c, w) for m in M for l in LANGS for w in ("main", "none", "lp")}
        ld = {(m, l): np.mean([logit(acc(m, l, "f16", w)) - logit(acc(m, l, c, w)) for w in (("mk",) if m in mk_only else ("mk", "mv"))], 0) for m in M for l in LANGS}   # MK and MV apart (L-A6)
        r["delta"] = ci(-np.mean([drop[m, l, "main"] for m in M for l in LANGS], 0))
        r["delta_none"] = ci(-np.mean([drop[m, l, "none"] for m in M for l in LANGS], 0))
        r["delta_gold_lp_per_token"] = ci(-np.mean([drop[m, l, "lp"] for m in M for l in LANGS], 0))
        gam = lambda f: np.mean([np.mean([f[m, l] for l in SLAVIC], 0) - f[m, "en"] for m in M], 0)
        r["gamma"] = ci(gam({(m, l): drop[m, l, "main"] for m in M for l in LANGS}))
        r["gamma_logit"] = ci(gam(ld))
        kept = {(m, l): acc(m, l, c) / acc(m, l, "f16") for m in M for l in LANGS}          # share of the accuracy that is kept (L-A6)
        r["gamma_share"] = ci(-gam(kept))
        r["kept_by_language"] = {l: ci(np.mean([kept[m, l] for m in M], 0)) for l in LANGS}
        r["kept"] = ci(np.mean([kept[m, l] for m in M for l in LANGS], 0))
        r["gamma_gold_lp"] = ci(gam({(m, l): drop[m, l, "lp"] for m in M for l in LANGS}))
        r["by_language"] = {l: ci(-np.mean([drop[m, l, "main"] for m in M], 0)) for l in LANGS}
        r["by_model"] = {m: ci(-np.mean([drop[m, l, "main"] for l in LANGS], 0)) for m in M}
        r["cells"] = {f"{m}/{l}": ci(-drop[m, l, "main"]) for m in M for l in LANGS}
        changed = sum(float((M[m][l, "f16"][i] != M[m][l, c][i]).sum()) for m in M for l in LANGS for i in (0, 1))
        r["changed_answers"] = int(changed)
        d, g, gl = r["delta"], r["gamma"], r["gamma_logit"]
        r["L3_rule"] = "confirmed" if d[2] < 0 and d[0] <= -0.02 else "drop below 2 points" if d[1] > -0.02 else "undetermined"
        gs = r["gamma_share"]
        r["L4_rule"] = ("not judged: at the floor" if r["kept"][0] < 0.25 else
                        ("confirmed" if gl[1] > 0 and gs[1] > 0 else "depends on the scale") if g[1] > 0 and g[0] >= 0.02 else
                        ("difference below 2 points" if gs[2] < 0.025 else "depends on the scale") if g[2] < 0.02 else "undetermined")
        r["unchanged_within_2_points"] = bool(-0.02 < d[1] and d[2] < 0.02)
        r["excludes_zero"] = dict(delta=bool(d[1] > 0 or d[2] < 0), gamma=bool(g[1] > 0 or g[2] < 0))
    res["verdict"] = dict(L3=res["conditions"].get("q4_0", {}).get("L3_rule"), L4=res["conditions"].get("q4_0", {}).get("L4_rule"),
                          q8_0_unchanged=res["conditions"].get("q8_0", {}).get("unchanged_within_2_points"))
    return res


def selftest():
    from statistics import NormalDist
    rng = np.random.default_rng(3)
    ph = NormalDist().inv_cdf

    def fake(base, shift):
        """Latent score per question, shared by the conditions: correct when noise < z(base) - shift[lang, cond]."""
        M = {}
        for m in "abc":
            M[m] = {}
            for l in LANGS:
                e, u = rng.normal(size=(100, 5)), rng.normal(size=(100, 1))
                x = 0.8 * e + 0.6 * u
                for c in ("f16", "q4_0", "q8_0"):
                    ok = (x < np.array([ph(base[l][0])] * 4 + [ph(base[l][1])]) - shift(l, c)).astype(float)
                    M[m][l, c] = (ok[:, :4], ok[:, 4], np.ones(100), -np.ones((100, 4)) - shift(l, c))
        return M
    eq = {l: (0.85, 0.65) for l in LANGS}
    r = analyze(fake(eq, lambda l, c: 0.0))
    assert r["verdict"] == dict(L3="drop below 2 points", L4="difference below 2 points", q8_0_unchanged=True) and r["conditions"]["q4_0"]["changed_answers"] == 0
    r = analyze(fake(eq, lambda l, c: 0.0 if c != "q4_0" else 0.2 if l == "en" else 0.8))
    assert r["verdict"]["L3"] == "confirmed" and r["verdict"]["L4"] == "confirmed", r["verdict"]
    uneven = {l: (0.97, 0.93) if l == "en" else (0.7, 0.45) for l in LANGS}         # the same latent shift, different baselines: must not be called confirmed
    r = analyze(fake(uneven, lambda l, c: 0.35 if c == "q4_0" else 0.0))
    assert r["conditions"]["q4_0"]["gamma"][0] > 0.02 and r["verdict"]["L4"] != "confirmed", r["conditions"]["q4_0"]
    low = {l: (0.9, 0.8) if l == "en" else (0.6, 0.45) for l in LANGS}
    r = analyze(fake(low, lambda l, c: 9.0 if c == "q4_0" else 0.0))                 # everything is lost: the points favour the lower baseline, no verdict
    assert r["conditions"]["q4_0"]["gamma"][2] < -0.1 and r["verdict"]["L4"].startswith("not judged")
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--mk-only", default="")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    mk = [x for x in a.mk_only.split(",") if x]

    def models(col):                                                                  # one model may sit in several directories: languages split over cards
        M = {}
        for d in a.dirs:
            m, part = M.setdefault(pathlib.Path(d).name.split(".main")[0], {}), load(d, col)
            assert not set(m) & set(part), f"{d}: the same language and condition twice"
            m.update(part)
        return M
    r = {c: analyze(models(c), mk) for c in ("official", "in_tags_joined")}
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(r, indent=1) + "\n")
    for c, x in r.items():
        print(c, x["verdict"], {k: [round(z, 4) for z in v["delta"] + v["gamma"]] for k, v in x["conditions"].items()})


if __name__ == "__main__":
    main()
