#!/usr/bin/env python3
"""Plans of results/2026-12-22_fix/PLAN.md section 3 from the measured sensitivities, and the plans of gate G2.

    python scripts/kv_alloc_plans.py plans --sens DATA/eurollm-1.7b --out PLANS/eurollm-1.7b.json      # input of kv_alloc_measure.py plans
    python scripts/kv_alloc_plans.py g2    --sens DATA/eurollm-1.7b --out PLANS/eurollm-1.7b.g2.json   # 12 random plans per budget
"""
import argparse
import csv
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "python"))
from tenzo.kv import alloc  # noqa: E402

LANGS = ("eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell")
SLAVIC = dict(ukr="pol", pol="ces", ces="pol", bul="ukr", deu="ukr", tur="ukr", ell="ukr", eng="ukr")
PRICES = [alloc.price(x) for x in alloc.LEVELS]
BUDGETS = (3, 4)          # hypotheses M1-M4
REMEDY = 5                # criterion L2-L4 of the paper: uniform L = 16, 4 bits without the overhead (amendment F-T6)


def load(path, eq=False, base=0):
    """(kl [windows, 2 * layers, levels], n [windows]); elements K0..K(n-1), V0..V(n-1); sums of KL per window. eq: only the first n_eq tokens.
    base: file measured from the uniform plan `base`; the entries are differences from it, at all of alloc.LEVELS."""
    levels = alloc.LEVELS if base else alloc.MEASURED
    a, b = ("n_eq", "kl_sum_eq") if eq else ("n", "kl_sum")
    allrows = list(csv.DictReader(open(path)))
    rows = [r for r in allrows if r["scheme"] != "base"]
    wins = sorted({int(r["window"]) for r in rows})
    layers = 1 + max(int(r["scheme"][1:].split(":")[0]) for r in rows)
    kl, n = np.full((len(wins), 2 * layers, len(levels)), np.nan), np.zeros(len(wins))
    for r in rows:
        el, level = r["scheme"].split(":")
        if int(level) in levels:
            w = wins.index(int(r["window"]))
            kl[w, int(el[1:]) + (layers if el[0] == "V" else 0), levels.index(int(level))] = float(r[b])
            n[w] = int(r[a])
    if base:
        zero = {int(r["window"]): float(r[b]) for r in allrows if r["scheme"] == "base"}
        kl[:, :, levels.index(base)] = 0
        for i, w in enumerate(wins):
            kl[i][:, [j for j, x in enumerate(levels) if x != base]] -= zero[w]
    assert not np.isnan(kl).any(), path
    return kl, n


def table(kl, n, windows):
    """Mean KL per token of every element at every level of alloc.LEVELS on the chosen windows (positions in the file)."""
    w = list(windows)
    t = kl[w].sum(0) / n[w].sum()
    if t.shape[1] == len(alloc.LEVELS):             # differences from a uniform base: may be negative; the last level is the zero of the element
        t = alloc.monotone(t)
        return t - t[:, -1:]
    return alloc.monotone(alloc.complete(np.maximum(t, 1e-12)))


def as_plan(options):
    lv = [alloc.LEVELS[j] for j in options]
    return dict(K=lv[:len(lv) // 2], V=lv[len(lv) // 2:])


def build(sens, eq, budgets=(*BUDGETS, REMEDY)):
    """sens, eq: {lang: load(...)} over whole windows and over equal numbers of tokens; the half plans use eq."""
    full = {x: table(*sens[x], range(16)) for x in LANGS}
    h1, h2 = ({x: table(*eq[x], r) for x in LANGS} for r in (range(8), range(8, 16)))
    i16 = alloc.LEVELS.index(16)
    part = {}
    for i, x in enumerate(LANGS):
        t = table(*sens[x], (2 * i, 2 * i + 1))
        part[x] = t / t[:, i16].sum()
    mix = sum(part.values())
    n = len(mix)
    out = {"*": {f"u{level}": as_plan([j] * n) for j, level in enumerate(alloc.LEVELS)}, **{x: {} for x in LANGS}}   # the uniform curve, for G in bits
    for b in budgets:
        def best(t):
            return as_plan(alloc.allocate(t, PRICES, b))
        uni = [PRICES.index(b)] * n
        out["*"].update({f"uni@{b}": as_plan(uni), f"E@{b}": best(full["eng"]), f"E1@{b}": best(h1["eng"]), f"E2@{b}": best(h2["eng"]), f"M@{b}": best(mix)})
        for x in LANGS:
            out[x][f"split@{b}"] = as_plan(alloc.split_plan(full[x], PRICES, b))
            out[x][f"N@{b}"] = best(mix - part[x])             # the mixture without x
            out[x][f"S@{b}"] = best(full[SLAVIC[x]])
            own = alloc.allocate(full[x], PRICES, b)
            for r in range(3):
                out[x][f"R{r}@{b}"] = shuffled(own, r, b, x)
            if x != "eng":
                out[x].update({f"X@{b}": best(full[x]), f"X1@{b}": best(h1[x]), f"X2@{b}": best(h2[x])})
    return out


ENGINE = {"q4_0": 4.5, "q5_0": 5.5, "q8_0": 8.5}       # cache types of llama.cpp used in its own budget, bits per element
ENGINE_BUDGET = 5.5


def build_engine(paths):
    """{name: plan} for llama.cpp from sensitivities at the ENGINE types: the uniform types, E and the own plan of every language in `paths`."""
    types, out = list(ENGINE), {}
    for lang, path in paths.items():
        s, n, layers = {}, 0, 0
        for r in csv.DictReader(open(path)):
            el, t = r["scheme"].split(":")
            s[el, t] = s.get((el, t), 0.0) + float(r["kl_sum"])
            layers = max(layers, int(el[1:]) + 1)
        t = alloc.monotone(np.array([[s[f"{k}{i}", x] for x in types] for k in "KV" for i in range(layers)]))
        best = [types[j] for j in alloc.allocate(t, list(ENGINE.values()), ENGINE_BUDGET, unit=0.5)]
        out["E" if lang == "eng" else f"X_{lang}"] = dict(K=best[:layers], V=best[layers:])
    out.update({x: dict(K=[x] * layers, V=[x] * layers) for x in types})
    out["K0"] = dict(K=["q8_0"] + ["q4_0"] * (layers - 1), V=["q4_0"] * layers)      # the simple recipe
    return out


FIRST = ("eng", "ukr", "pol", "ces", "bul")            # languages of the criterion L1-L4


def build_first(sens, eq, b=REMEDY):
    """The plans of the first stage on the FIRST languages: the same definitions as in `build`, without those that need all eight."""
    n = sens["eng"][0].shape[1]
    best = lambda t: as_plan(alloc.allocate(t, PRICES, b))
    part = lambda x, r: best(table(*eq[x], r))
    out = {"*": {f"u{level}": as_plan([j] * n) for j, level in enumerate(alloc.LEVELS)}, **{x: {} for x in FIRST}}
    out["*"].update({f"uni@{b}": as_plan([PRICES.index(b)] * n), f"E@{b}": best(table(*sens["eng"], range(16))), f"E1@{b}": part("eng", range(8)), f"E2@{b}": part("eng", range(8, 16))})
    for x in FIRST:
        t = table(*sens[x], range(16))
        own = alloc.allocate(t, PRICES, b)
        out[x][f"split@{b}"] = as_plan(alloc.split_plan(t, PRICES, b))
        for r in range(3):
            out[x][f"R{r}@{b}"] = shuffled(own, r, b, x)
        if x != "eng":
            out[x].update({f"X@{b}": as_plan(own), f"X1@{b}": part(x, range(8)), f"X2@{b}": part(x, range(8, 16))})
    return out


def build_simple(sens_eng, b=REMEDY):
    """F-T12, everything from English: split, E and K0 = split with 9 bits for the keys of layer 0, paid for by the bits whose loss costs least."""
    t = table(*sens_eng, range(16))
    split = [int(j) for j in alloc.split_plan(t, PRICES, b)]
    p = list(split)
    p[0] = len(PRICES) - 1
    while np.mean([PRICES[j] for j in p]) > b + 1e-9:
        i = min((i for i in range(1, len(p)) if p[i] > 0), key=lambda i: (t[i, p[i] - 1] - t[i, p[i]]) / (PRICES[p[i]] - PRICES[p[i] - 1]))
        p[i] -= 1
    return {"*": {f"splitE@{b}": as_plan(split), f"E@{b}": as_plan(alloc.allocate(t, PRICES, b)), f"K0@{b}": as_plan(p), f"u{2 ** (b - 1)}": as_plan([PRICES.index(b)] * len(p))}}


def build_mix(eq, b=REMEDY):
    """F-T15: plans of equal calibration volume (16 windows, the first n_eng tokens of each; NTREX is parallel, so also the same texts).
    E = English; Xq = the own language; Mq = window w comes from language w mod 5; Nq = the same without the own language, w mod 4; N = the four other languages in full."""
    n = eq["eng"][0].shape[1]
    best = lambda t: as_plan(alloc.allocate(t, PRICES, b))

    def mixed(langs):
        pick = [langs[w % len(langs)] for w in range(16)]
        return best(table(np.stack([eq[x][0][w] for w, x in enumerate(pick)]), np.array([eq[x][1][w] for w, x in enumerate(pick)]), range(16)))

    out = {"*": {f"u{2 ** (b - 1)}": as_plan([PRICES.index(b)] * n), f"E@{b}": best(table(*eq["eng"], range(16))), f"Mq@{b}": mixed(FIRST)}}
    for x in FIRST[1:]:
        rest = [y for y in FIRST if y != x]
        out[x] = {f"Xq@{b}": best(table(*eq[x], range(16))), f"Nq@{b}": mixed(rest), f"N@{b}": best(np.mean([table(*eq[y], range(16)) for y in rest], 0))}
    return out


def build_far(eq, b=REMEDY):
    """F-T16: plans without any Slavic language, volume as in build_mix. Ld, Lt, Le = German, Turkish, Greek alone; W4 = eng, deu, tur, ell by turns; W3 = the same without English."""
    n = eq["eng"][0].shape[1]

    def plan(langs):
        pick = [langs[w % len(langs)] for w in range(16)]
        return as_plan(alloc.allocate(table(np.stack([eq[x][0][w] for w, x in enumerate(pick)]), np.array([eq[x][1][w] for w, x in enumerate(pick)]), range(16)), PRICES, b))

    names = {"E": ["eng"], "Ld": ["deu"], "Lt": ["tur"], "Le": ["ell"], "W4": ["eng", "deu", "tur", "ell"], "W3": ["deu", "tur", "ell"]}
    out = {"*": {f"u{2 ** (b - 1)}": as_plan([PRICES.index(b)] * n), **{f"{k}@{b}": plan(v) for k, v in names.items()}}}
    return {**out, **{x: {f"Xq@{b}": plan([x])} for x in ("ukr", "pol", "ces", "bul")}}


def shuffled(own, r, b, x):
    """The own plan with its layers shuffled, K and V apart: same bits, wrong places."""
    rng, n = np.random.default_rng([r, b, LANGS.index(x)]), len(own)
    return as_plan([*rng.permutation(own[:n // 2]), *rng.permutation(own[n // 2:])])


def random_plans(n, budget, count=12, seed=0):
    """n random exchanges of one bit between two elements, from the uniform plan: the same number in every plan, so its size does not order them."""
    rng = np.random.default_rng(seed)
    cost = [int(p) for p in PRICES[:-1]]              # 2..7 bits: one step = one bit
    plans = []
    for _ in range(count):
        p = np.full(n, cost.index(budget))
        for _ in range(n):
            a, b = rng.choice(n, 2, replace=False)
            if p[a] > 0 and p[b] < len(cost) - 1:
                p[a] -= 1
                p[b] += 1
        plans.append(p.tolist())
    return plans


def spearman(a, b):
    ra, rb = (np.array([(x < v).sum() + ((x == v).sum() - 1) / 2 for v in x]) for x in (np.asarray(a), np.asarray(b)))
    return float(np.corrcoef(ra, rb)[0, 1])


def check_g2(f, tag="sens", run="g2", budgets=BUDGETS, windows=range(4)):
    """Gate G2: does the sum over elements order 12 plans of the same budget as their true KL does, better than a sum with equal elements."""
    base = int(tag.split("-base")[1]) if "-base" in tag else 0
    group = json.loads((f / "g2.json").read_text())["*"]
    out = {}
    for b in budgets:
        for x in ("eng", "ukr"):
            t = table(*load(f / f"{tag}_ntrex_{x}.csv", base=base), windows)
            real = {}
            for r in csv.DictReader(open(f / f"{run}_ntrex_{x}.csv")):
                k, n = real.get(r["scheme"], (0, 0))
                real[r["scheme"]] = (k + float(r["kl_sum"]), n + int(r["n"]))
            names = [n for n in group if n.endswith(f"@{b}")]
            opts = [[alloc.LEVELS.index(v) for v in group[n]["K"] + group[n]["V"]] for n in names]
            y = [real[n][0] / real[n][1] for n in names]
            pred = [sum(t[e, j] for e, j in enumerate(o)) for o in opts]
            flat = [sum(t.mean(0)[j] for j in o) for o in opts]
            s, s0 = spearman(pred, y), spearman(flat, y)
            out[f"{x}@{b}"] = dict(spearman=s, spearman_equal_elements=s0, ratio_median=float(np.median(np.array(y) / pred)), kl=[min(y), max(y)], ok=s >= 0.8 and s > s0)
        out[f"pass@{b}"] = all(out[f"{x}@{b}"]["ok"] for x in ("eng", "ukr"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("plans", "g2"))
    ap.add_argument("--sens", required=True)
    ap.add_argument("--tag", default="sens", help="sens, or sens-base4 / sens-base8 (fallback of G2)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    f = pathlib.Path(a.sens)
    if a.mode == "g2":
        n = load(f / f"{a.tag}_ntrex_eng.csv")[0].shape[1]
        out = {"*": {f"r{j}@{b}": as_plan(p) for b in BUDGETS for j, p in enumerate(random_plans(n, b))}}
    else:
        base = int(a.tag.split("-base")[1]) if "-base" in a.tag else 0
        sens, eq = ({x: load(f / f"{a.tag}_ntrex_{x}.csv", e, base) for x in LANGS} for e in (False, True))
        out = build(sens, eq, (int(PRICES[alloc.LEVELS.index(base)]),) if base else BUDGETS)
    for group in out.values():
        for name, p in group.items():
            if "@" not in name:
                continue
            assert alloc.mean_price([alloc.LEVELS.index(v) for v in p["K"] + p["V"]], PRICES) <= int(name.split("@")[1]) + 1e-9, name
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(out) + "\n")
    print({k: len(v) for k, v in out.items()})


if __name__ == "__main__":
    main()
