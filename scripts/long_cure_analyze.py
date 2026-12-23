#!/usr/bin/env python3
"""Amendment L-A5 (results/2026-12-22_long/PLAN.md): how much needle accuracy a per-layer plan returns. Bootstrap over contexts and, as a second computation, a paired t interval over contexts.

    python scripts/long_cure_analyze.py DIR/qwen3-4b.main.8192 --out results/2026-12-22_long/cure.json
    python scripts/long_cure_analyze.py LANE0/llama-3.1-8b.main.8192 LANE1/llama-3.1-8b.main.8192 --out ...       # amendment L-A8, languages split over two cards
    python scripts/long_cure_analyze.py --selftest
"""
import argparse
import json
import pathlib

import numpy as np

from long_needle_analyze import LANGS, NB, load

T1, K0, MID, MID2, LOW = "plan-en55", "plan-k0", "plan-k18", "plan-k16", "plan-low"
PAIRS = {"T1 plan - q5_0": (T1, "q5_0"), "T2 recipe - q4_0": (K0, "q4_0"), "T3 recipe - plan": (K0, T1), "control: recipe - layer 18": (K0, MID), "control: recipe - layer 16": (K0, MID2), "T6 low plan - recipe": (LOW, K0), "recipe - q5_0": (K0, "q5_0"),
         "damage q4_0": ("q4_0", "f16"), "damage q5_0": ("q5_0", "f16"), "left after plan": (T1, "f16"), "left after recipe": (K0, "f16")}
MARGIN = 0.02


def rule(c):
    return "confirmed" if c[1] > 0 and c[0] >= MARGIN else "below 2 points" if c[2] < MARGIN else "undetermined"


def analyze(M, mib=None, seed=0):
    n = len(next(iter(M.values()))[1])
    idx = np.concatenate([np.arange(n)[None], np.random.default_rng(seed).integers(0, n, (NB, n))])
    x = {k: (v[0].mean(1) + v[1]) / 2 for k, v in M.items()}                 # main measure per context: half MK, half MV
    ci = lambda v, a: [round(float(z), 4) for z in (v[0], *np.percentile(v[1:], [50 * a, 100 - 50 * a]))]
    conds = {c for _, c in M}
    res = dict(contexts=n, accuracy={l: {c: round(float(x[l, c].mean()), 4) for c in sorted(conds)} for l in LANGS},
               parts={w: {l: {c: round(float(M[l, c][i].mean()), 4) for c in sorted(conds)} for l in LANGS} for i, w in enumerate(("mk", "mv", "none", "gold_lp_per_token"))}, pairs={}, share_returned={},
               kept_by_language={c: {l: ci((x[l, c][idx].mean(1) / x[l, "f16"][idx].mean(1)), 0.05 / 4) for l in LANGS} for c in sorted(conds - {"f16"})})
    for name, (a, b) in PAIRS.items():
        if not {a, b} <= conds:
            continue
        d = {l: x[l, a] - x[l, b] for l in LANGS}
        m = np.mean([d[l] for l in LANGS], 0)
        half = (1.95996 + (1.95996 ** 3 + 1.95996) / (4 * (n - 1))) * m.std(ddof=1) / n ** 0.5       # t quantile, 1.984 at n = 100
        r = res["pairs"][name] = dict(mean=ci(m[idx].mean(1), 0.05), second_t=[round(float(z), 4) for z in (m.mean(), m.mean() - half, m.mean() + half)],
                                      by_language={l: ci(d[l][idx].mean(1), 0.05 / 4) for l in LANGS},                                 # 98.75 %: four languages
                                      slavic_minus_english=ci((np.mean([d[l] for l in LANGS[1:]], 0) - d["en"])[idx].mean(1), 0.05),
                                      gold_lp=ci(np.mean([(M[l, a][3] - M[l, b][3]).mean(1) for l in LANGS], 0)[idx].mean(1), 0.05))
        if name[:2] in ("T1", "T2"):
            if name[:2] == "T1" and mib is not None and mib[T1] > mib["q5_0"]:       # T1 compares at no more memory, measured on the allocated tensors
                r["verdict"] = "no verdict: the plan takes more memory than q5_0"
                continue
            r["verdict"], r["verdict_by_language"] = rule(r["mean"]), {l: rule(v) for l, v in r["by_language"].items()}
        if name[:2] == "T6":
            r["verdict"] = ("no verdict: the plan takes more memory than the recipe" if mib is not None and mib[LOW] > mib[K0] else "the plan is worse" if r["mean"][2] < 0 else
                            dict(confirmed="the plan is better").get(rule(r["mean"]), rule(r["mean"])))
        if name[:2] == "T3":
            r["verdict"] = "not worse by 2 points" if r["mean"][1] > -MARGIN else "worse" if r["mean"][2] < 0 else "undetermined"
    if "damage q4_0" in res["pairs"] and res["pairs"]["damage q4_0"]["mean"][2] < -MARGIN:       # a share only makes sense when there is damage
        for c in sorted(conds & {T1, K0, MID, MID2, LOW, "q5_0"}):
            up, lo = (np.mean([(x[l, p] - x[l, q])[idx].mean(1) for l in LANGS], 0) for p, q in ((c, "q4_0"), ("f16", "q4_0")))
            res["share_returned"][c] = ci(up / lo, 0.05)
    if "damage q5_0" in res["pairs"]:
        res["q4_0_damage_shown"] = bool(res["pairs"]["damage q4_0"]["mean"][2] < -MARGIN)
        res["nothing_to_repair_at_5.5_bits"] = bool(res["pairs"]["damage q5_0"]["mean"][1] > -MARGIN)
    return res


def selftest():
    rng = np.random.default_rng(1)
    lost = {"f16": 0, "q4_0": 0.6, "q5_0": 0.15, T1: 0.02, K0: 0.05, MID: 0.6}

    def fake(lost):
        M = {}
        for l in LANGS:
            u, v = rng.random((100, 5)), rng.random((100, 5))
            for c, s in lost.items():
                ok = ((u < 0.8) & (v >= s)).astype(float)
                M[l, c] = (ok[:, :4], ok[:, 4], np.ones(100), -np.ones((100, 4)) * (0.1 + s))
        return M
    r = analyze(fake(lost))
    assert [r["pairs"][k]["verdict"] for k in list(PAIRS)[:2]] == ["confirmed"] * 2 and 0.8 < r["share_returned"][K0][0] < 1 and not r["nothing_to_repair_at_5.5_bits"]
    assert all(abs(a - b) < 0.01 for p in r["pairs"].values() for a, b in zip(p["mean"], p["second_t"]))
    assert analyze(fake(lost), {T1: 2, "q5_0": 1})["pairs"]["T1 plan - q5_0"]["verdict"].startswith("no verdict")
    r = analyze(fake(dict.fromkeys(lost, 0)))
    assert [r["pairs"][k]["verdict"] for k in list(PAIRS)[:3]] == ["below 2 points"] * 2 + ["not worse by 2 points"] and not r["share_returned"] and r["nothing_to_repair_at_5.5_bits"]
    f = fake({"f16": 0, "q4_0": 0.6, K0: 0.3, LOW: 0.02, MID2: 0.6})
    assert analyze(f, {LOW: 1, K0: 1})["pairs"]["T6 low plan - recipe"]["verdict"] == "the plan is better" and analyze(f, {LOW: 2, K0: 1})["pairs"]["T6 low plan - recipe"]["verdict"].startswith("no verdict")
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    M, runs, same = {}, {}, set()
    for d in a.dirs:
        x, run = load(d), json.loads((pathlib.Path(d) / "run.json").read_text())
        assert not set(x) & set(M), "a language and condition measured twice"
        M.update(x)
        runs.update(run["runs"])
        same.add((run["model"], run["gpu"].splitlines()[0], run["gguf_sha256"], run["contexts"], run["tokens"]))
        assert all(run[g]["identical"] for g in ("G-E1", "G-E5")), run
    assert len(same) == 1, same
    cache = {k.split("_", 1)[1]: dict(mib=v["cache_mib"], bits=v["bits"]) for k, v in runs.items() if k.startswith("en_")}
    r = analyze(M, {k: v["mib"] for k, v in cache.items()})
    r["cache"] = cache
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps(r, indent=1) + "\n")
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
