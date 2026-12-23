#!/usr/bin/env python3
"""F-T15 (results/2026-12-22_fix/PLAN.md): is a plan chosen on a mixture of languages better than the plan of English, at equal calibration volume?

    python scripts/kv_alloc_mix.py --data results/2026-12-22_fix/data

Differences of ln KL per token, mean of ukr, pol, ces, bul; per model with a bootstrap over windows, over models with a t interval. All plans of one comparison come from one run.
"""
import argparse
import pathlib

import numpy as np

import kv_alloc_gains as G
import kv_alloc_verdicts as V

PAIRS = [("Nq", "E"), ("Mq", "E"), ("N", "E"), ("Xq", "E"), ("Nq", "Xq"), ("Mq", "Xq"), ("N", "Xq")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=pathlib.Path, required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    for corpus in ("ntrex", "flores"):
        models = sorted(d.name for d in a.data.iterdir() if all((d / f"mix_{corpus}_{x}.csv").exists() for x in V.SLAV))
        data = {m: {x: G.read(a.data / m / f"mix_{corpus}_{x}.csv") for x in V.SLAV} for m in models}
        print(f"== {corpus}, {len(models)} models: {', '.join(models)}")
        for p, q in PAIRS:
            cells, means = [], []
            for m in models:
                n = len(data[m]["ukr"]["u16"])

                def f(i):
                    kl = lambda x, s: data[m][x][f"{s}@{G.B}"][i, 0].sum()          # the same tokens in both plans: the count cancels
                    return np.mean([np.log(kl(x, p) / kl(x, q)) for x in V.SLAV])

                lo, hi = np.percentile([f(rng.integers(0, n, n)) for _ in range(1000)], [2.5, 97.5])
                means.append(f(np.arange(n)))
                cells.append(f"{means[-1]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
            t = V.interval(means)
            print(f"{p:>2s} - {q:2s}", " | ".join(cells), f"|| mean {t['mean']:+.3f}, t [{t['lo']:+.3f}, {t['hi']:+.3f}]")


if __name__ == "__main__":
    main()
