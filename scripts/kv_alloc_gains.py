#!/usr/bin/env python3
"""Gains G of the plans at budget 5 and the premium of the language, with paired 95 % intervals over windows (one model at a time, not a verdict).

    python scripts/kv_alloc_gains.py MODEL_DIR --corpus ntrex|flores [--csv OUT.csv]

Reads test_<corpus>_<lang>.csv or, for the first stage, first_<corpus>_<lang>.csv. The CSV has the columns of `G.csv` of kv_alloc_verdicts.py.
"""
import argparse
import csv
import pathlib

import numpy as np

import kv_alloc_plans as P
import kv_alloc_verdicts as V

B = P.REMEDY


def read(path):
    """{scheme: array (windows, 2) of KL sum and tokens}"""
    out = {}
    for r in csv.DictReader(open(path)):
        out.setdefault(r["scheme"], {})[int(r["window"])] = (float(r["kl_sum"]), int(r["n"]))
    return {s: np.array([w[k] for k in sorted(w)]) for s, w in out.items()}


def gains(data, idx):
    """{lang: {premium, plan: G}} on the windows idx, the same for every language (NTREX and FLORES are parallel)."""
    kl = {x: {s: a[idx, 0].sum() / a[idx, 1].sum() for s, a in t.items()} for x, t in data.items()}
    base = f"u{2 ** (B - 1)}"
    return {x: {"premium": V.bits_gain(t, kl["eng"][base], B), **{s[:-2]: V.bits_gain(t, t[s], B) for s in t if s.endswith(f"@{B}")}} for x, t in kl.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", type=pathlib.Path)
    ap.add_argument("--corpus", default="ntrex", choices=("ntrex", "flores"))
    ap.add_argument("--csv")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    data = {}
    for x in P.LANGS:
        f = next((f for f in (a.dir / f"{t}_{a.corpus}_{x}.csv" for t in ("test", "first")) if f.exists()), None)
        if f:
            data[x] = read(f)
    n = {len(v) for t in data.values() for v in t.values()}
    assert len(n) == 1, n
    n = n.pop()
    g, rng = gains(data, np.arange(n)), np.random.default_rng(0)
    boot = [gains(data, rng.integers(0, n, n)) for _ in range(a.boot)]
    rnd = lambda t: np.mean([t[f"R{r}"] for r in range(3)])
    slav = [x for x in V.SLAV if x in data]
    show = {"premium": lambda t: t["premium"], "E": lambda t: t["E"], "X": lambda t: t.get("X", np.nan), "split": lambda t: t["split"], "R": rnd,
            "E-premium": lambda t: t["E"] - t["premium"], "E-split": lambda t: t["E"] - t["split"], "E-R": lambda t: t["E"] - rnd(t), "X-E": lambda t: t.get("X", np.nan) - t["E"],
            "E/X": lambda t: t["E"] / t.get("X", np.nan)}
    print(a.dir.name, a.corpus, n, "windows")
    for name, f in show.items():
        cells = [f"{x} {f(g[x]):+.3f}" for x in data if np.isfinite(f(g[x]))]
        m = lambda t: np.mean([f(t[x]) for x in slav])
        lo, hi = np.percentile([m(t) for t in boot], [2.5, 97.5])
        print(f"{name:10s}", "  ".join(cells), f"| Slavic mean {m(g):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    if a.csv:
        with open(a.csv, "w") as h:
            w = csv.writer(h, lineterminator="\n")
            w.writerow(["model", "lang", "budget", "plan", "G_bits", "premium_bits"])
            w.writerows([a.dir.name, x, B, p, f"{v:.4f}", f"{t['premium']:.4f}"] for x, t in g.items() for p, v in t.items() if p not in ("premium", "uni"))


if __name__ == "__main__":
    main()
