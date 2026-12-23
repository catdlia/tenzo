#!/usr/bin/env python3
"""F-T18 (results/2026-12-22_fix/PLAN.md): the best plan of q4_0, q5_0, q8_0 that is not larger than the recipe K0 (q4_0 everywhere, the keys of layer 0 in q8_0).

    kv_alloc_low.py sens --model qwen3-4b --part 0:8 --out OUT      # calibration windows LO..HI-1 of 16; window w is NTREX window w of language w mod 5
    kv_alloc_low.py plan --model qwen3-4b --out OUT                 # joins the parts: OUT/<model>/low_plans.json with the choice and the promise
"""
import argparse
import csv
import json
import pathlib

import numpy as np

import bits_measure as bm
import kv_alloc_plans as P
from tenzo.kv import alloc
from tenzo.kv import plan as tool

TYPES, PRICES = list(tool.ENGINE), list(tool.ENGINE.values())


def choose(table):
    """(plan of the recipe's size, promise = share of the recipe's KL that it removes, by adding up single layers)"""
    n = len(table) // 2
    best = alloc.allocate(table, PRICES, PRICES[0] + (PRICES[2] - PRICES[0]) / len(table), 0.5)
    recipe = [2] + [0] * (len(table) - 1)
    kl = lambda p: float(sum(table[e, j] for e, j in enumerate(p)))
    return dict(K=[TYPES[j] for j in best[:n]], V=[TYPES[j] for j in best[n:]]), 1 - kl(best) / kl(recipe)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("sens", "plan"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-dir")
    ap.add_argument("--part", default="0:16")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    d = a.out / a.model
    d.mkdir(parents=True, exist_ok=True)
    if a.mode == "sens":
        repo, rev, group, _, _ = bm.MODELS[a.model]
        lo, hi = map(int, a.part.split(":"))
        seqs = [(x := P.FIRST[w % 5], bm.read_ids("ntrex", group, x, 16)[0][w]) for w in range(lo, hi)]
        runner = bm.HFRunner(a.model_dir or repo, a.device, "legacy32", a.threads, revision=None if a.model_dir else rev)
        tool.Measure(runner, a.rows).sensitivities(seqs, d / f"low_sens_{lo:02d}.csv", "llamacpp")
        return
    rows, windows = [], 0
    for f in sorted(d.glob("low_sens_*.csv")):          # every part counts its windows from 0
        part = list(csv.DictReader(open(f)))
        rows += [{**r, "window": int(r["window"]) + windows} for r in part]
        windows = 1 + max(r["window"] for r in rows)
    assert windows == 16, windows
    with open(d / "sens_llamacpp.csv", "w", newline="") as f:
        w = csv.DictWriter(f, tool.FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    mix, promise = choose(tool.read_table(d / "sens_llamacpp.csv", "llamacpp"))
    n = len(mix["K"])
    out = {"L": mix, "K0": dict(K=["q8_0"] + ["q4_0"] * (n - 1), V=["q4_0"] * n), "q4_0": dict(K=["q4_0"] * n, V=["q4_0"] * n), "q5_0": dict(K=["q5_0"] * n, V=["q5_0"] * n)}
    (d / "low_plans.json").write_text(json.dumps({"*": out, "promise": promise}) + "\n")
    print("promise against the recipe: %.1f%% less KL" % (100 * promise), [(k + str(i), t) for k in "KV" for i, t in enumerate(mix[k]) if t != "q4_0"])


if __name__ == "__main__":
    main()
