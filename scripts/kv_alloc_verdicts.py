#!/usr/bin/env python3
"""Hypotheses M1-M4 of results/2026-12-22_fix/PLAN.md section 5 from the CSV of kv_alloc_measure.py.

    python scripts/kv_alloc_verdicts.py --data results/2026-12-22_fix/data --out results/2026-12-22_fix/verdicts.json

DATA/<model>/: sens_ntrex_<lang>.csv (calibration), cal_ntrex_<lang>.csv (uni on calibration windows), test_ntrex_<lang>.csv, test_flores_<lang>.csv.
"""
import argparse
import csv
import json
import math
import pathlib

import numpy as np

import kv_alloc_plans as P
from tenzo.kv import alloc

OTHER = P.LANGS[1:]
SLAV = ("ukr", "pol", "ces", "bul")
T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365}   # two-sided 95 %, by the number of models


def kl_means(path):
    s, n = {}, {}
    for r in csv.DictReader(open(path)):
        s[r["scheme"]] = s.get(r["scheme"], 0.0) + float(r["kl_sum"])
        n[r["scheme"]] = n.get(r["scheme"], 0) + int(r["n"])
    return {k: s[k] / n[k] for k in s}


def interval(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) < 2:
        return dict(n=len(x), mean=float(x.mean()) if len(x) else None, lo=-math.inf, hi=math.inf, positive=int((x > 0).sum()))
    h = T975[len(x)] * x.std(ddof=1) / math.sqrt(len(x))
    return dict(n=len(x), mean=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h), positive=int((x > 0).sum()))


def ranks(x):
    """Average ranks."""
    x = np.asarray(x)
    return np.array([(x < v).sum() + ((x == v).sum() - 1) / 2 for v in x])


def rho(a, b):
    """Spearman within K and within V, averaged."""
    h = len(a) // 2
    return float(np.mean([np.corrcoef(ranks(a[s]), ranks(b[s]))[0, 1] for s in (slice(0, h), slice(h, None))]))


def rule_m1(g):
    i = interval(g)
    return "confirmed" if i["lo"] > 0 and i["mean"] >= 0.05 and i["positive"] >= 5 / 6 * i["n"] else "refuted" if i["hi"] < 0.05 else "undecided"


def rule_m2(d, gain_e):
    i, g = interval(d), interval(gain_e)
    if i["lo"] > 0 and i["mean"] >= 0.05 and i["positive"] >= 5 / 6 * i["n"]:
        return "confirmed"
    if i["lo"] > -0.05 and i["hi"] < 0.05:
        return "english is enough" if g["lo"] > 0 else "the method does not separate plans"
    return "undecided"


def rule_m3(h, guard, versus_e):
    i = interval(h)
    if i["n"] < 4:
        return "not enough data"
    if i["hi"] < 0 and np.mean(guard) <= 0.05:
        return "confirmed" if interval(versus_e)["hi"] < 0 else "confirmed, but the plan of English halves it too"
    return "refuted" if i["lo"] > 0 else "undecided"


def rule_m4(r):
    i = interval(r)
    if i["n"] < 4:
        return "not enough data"
    return "confirmed" if i["lo"] >= 0.9 else "refuted" if i["hi"] < 0.9 else "undecided"


def bits_gain(curve, kl, budget):
    """G: bits of the uniform cache with the same KL, minus the budget; linear in log KL between levels."""
    y = np.minimum.accumulate(np.log([curve[f"u{x}"] for x in alloc.LEVELS]))
    return float(np.interp(-math.log(kl), -y, P.PRICES)) - budget


def model_numbers(d):
    def held_out(c, x):
        out = {}
        for tag in ("test", "test-b3", "test-b4"):              # the last two: budgets that needed the fallback of gate G2
            if (d / f"{tag}_{c}_{x}.csv").exists():
                out.update(kl_means(d / f"{tag}_{c}_{x}.csv"))
        return out

    test = {x: [held_out(c, x) for c in ("ntrex", "flores")] for x in P.LANGS}
    cal = {x: kl_means(d / f"cal_ntrex_{x}.csv") for x in P.LANGS}

    def l(name, x):
        return float(np.mean([math.log(t[name]) for t in test[x]]))

    out = {}
    for b in (*P.BUDGETS, P.REMEDY):
        if any(f"E@{b}" not in t for x in P.LANGS for t in test[x]):
            continue                                            # this budget is not measured yet
        pair = {}
        for x in OTHER:
            L = {n: l(f"{n}@{b}", x) for n in ("uni", "split", "E", "E1", "E2", "X", "X1", "X2", "M", "N", "S", "R0", "R1", "R2")}
            L["R"] = (L["R0"] + L["R1"] + L["R2"]) / 3
            A = {n: L[n] - l(f"{n if n != 'X' else 'E'}@{b}", "eng") for n in ("uni", "E", "M", "X")}
            pair[x] = dict(g=L["uni"] - L["X"], g_split=L["split"] - L["X"], g_random=L["R"] - L["X"], split_differs=abs(L["split"] - L["uni"]) > 1e-9,
                           d=(L["E1"] + L["E2"] - L["X1"] - L["X2"]) / 2, d16=L["E"] - L["X"], d_slavic=L["S"] - L["X"], noise=L["X1"] - L["X2"], gain_e=L["uni"] - L["E"],
                           premium_cal=math.log(cal[x][f"uni@{b}"] / cal["eng"][f"uni@{b}"]) if b in P.BUDGETS else None, premium=A, h=A["M"] - A["uni"] / 2, m_minus_e=A["M"] - A["E"], mix_without=L["N"] - L["uni"],
                           kl_uni=math.exp(L["uni"]), G={n: bits_gain(test[x][0], test[x][0][f"{n}@{b}"], b) for n in ("E", "X", "M", "split", "R0", "R1", "R2")},
                           premium_bits=bits_gain(test[x][0], test["eng"][0]["u16"], P.PRICES[alloc.LEVELS.index(16)]))   # bits x needs more than English at L = 16
        out[b] = dict(pairs=pair, guard=l(f"M@{b}", "eng") - l(f"uni@{b}", "eng"))
    return out


def order_numbers(d):
    """M4: rho* per language on halves with equal numbers of tokens, sensitivity = KL of the element at L = 16."""
    i16 = alloc.LEVELS.index(16)
    eq = {x: P.load(d / f"sens_ntrex_{x}.csv", eq=True) for x in P.LANGS}
    s = {x: [P.table(*eq[x], r)[:, i16] for r in (range(8), range(8, 16))] for x in P.LANGS}
    out = {}
    for x in OTHER:
        within = rho(*s["eng"]), rho(*s[x])
        between = (rho(s["eng"][0], s[x][1]) + rho(s["eng"][1], s[x][0])) / 2
        out[x] = dict(within_eng=within[0], within=within[1], between=between, rho_star=between / math.sqrt(within[0] * within[1]) if min(within) >= 0.6 else None)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dirs = [d for d in sorted(pathlib.Path(a.data).iterdir()) if (d / "test_flores_ell.csv").exists()]
    num = {d.name: model_numbers(d) for d in dirs}
    order = {d.name: order_numbers(d) for d in dirs}
    res = dict(models=list(num), final=len(num) == 6 and all(b in v for v in num.values() for b in P.BUDGETS), budgets={}, M4={}, numbers=num, order=order)

    def per_model(b, key, langs=OTHER, keep=lambda p: True):
        v = [[p[key] for x, p in num[m][b]["pairs"].items() if x in langs and keep(p)] for m in num if b in num[m]]
        return [float(np.mean(x)) for x in v if x]

    for b in P.BUDGETS:
        r = {}
        for label, keep in (("all", lambda p: True), ("kl_uni<=1", lambda p: p["kl_uni"] <= 1)):
            sel = lambda p, keep=keep: keep(p) and p["premium_cal"] >= 0.10
            guard = [num[m][b]["guard"] for m in num if b in num[m] and any(sel(p) for p in num[m][b]["pairs"].values())]
            f = lambda k, keep=keep, **kw: per_model(b, k, keep=keep, **kw)
            r[label] = dict(M1=rule_m1(f("g")), M2=rule_m2(f("d"), f("gain_e")), M3=rule_m3(f("h", keep=sel), guard, f("m_minus_e", keep=sel)) if guard else "not enough data",
                            intervals={k: interval(f(k)) for k in ("g", "g_split", "g_random", "d", "d16", "d_slavic", "gain_e")},
                            slavic={k: interval(f(k, langs=SLAV)) for k in ("d", "d16")}, h=interval(f("h", keep=sel)), m_minus_e=interval(f("m_minus_e", keep=sel)))
        r["split_differs"] = sum(p["split_differs"] for m in num if b in num[m] for p in num[m][b]["pairs"].values())
        res["budgets"][b] = r
    for label, ms in (("all", list(num)), ("without qwen3-1.7b", [m for m in num if m != "qwen3-1.7b"])):
        v = [[p["rho_star"] for p in order[m].values() if p["rho_star"] is not None] for m in ms]
        v = [float(np.mean(x)) for x in v if x]
        res["M4"][label] = dict(verdict=rule_m4(v), rho_star=interval(v), raw=interval([np.mean([p["between"] for p in order[m].values()]) for m in ms]))
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1, default=float) + "\n")
    with open(pathlib.Path(a.out).with_name("G.csv"), "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["model", "lang", "budget", "plan", "G_bits", "premium_bits"])
        w.writerows([m, x, b, n, f"{g:.4f}", f"{p['premium_bits']:.4f}"] for m in num for b in (*P.BUDGETS, P.REMEDY) if b in num[m] for x, p in num[m][b]["pairs"].items() for n, g in p["G"].items())
    for b, r in res["budgets"].items():
        print("budget", b, {k: r["all"][k] for k in ("M1", "M2", "M3")})
    print("M4", {k: v["verdict"] for k, v in res["M4"].items()}, "" if res["final"] else f"INTERIM, {len(num)} models")


if __name__ == "__main__":
    main()
