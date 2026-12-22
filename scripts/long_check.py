#!/usr/bin/env python3
"""Second computation of part 1, sharing no code with long_analyze.py: per-token npz files instead of blocks.csv, bisection on ln KL(b) instead of a closed form,
jackknife over documents instead of the bootstrap.

    python scripts/long_check.py RAW_DIR/<model> ... [--part1 results/2026-12-22_long/part1.json] [--windows 24]
"""
import argparse
import json
import math
import pathlib

import numpy as np

ORDER = ["u8", "u16", "u32", "u64", "q4_0"]
X = ["ukr", "pol", "ces", "deu"]


def mean_kl(tok, lang, arm, scheme, ws):
    v = np.concatenate([tok[lang, w][f"{arm}.kl"][ORDER.index(scheme)] for w in ws])
    return math.fsum(v) / len(v)


def bits(curve, target):
    """b with f(b) = ln target, f piecewise linear through (3, 4, 5, 6), by bisection on [-6, 16]."""
    def f(b):
        i = min(max(int(math.floor(b)) - 3, 0), 2)
        return curve[i] + (b - 3 - i) * (curve[i + 1] - curve[i])
    lo, hi = -6.0, 16.0
    for _ in range(80):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if f(m) > math.log(target) else (lo, m)
    return lo


def change(tok, ws):
    d = {}
    for arm in ("A256", "A4096"):
        en = mean_kl(tok, "eng", arm, "u16", ws)
        d[arm] = [bits([math.log(mean_kl(tok, x, arm, s, ws)) for s in ORDER[:4]], en) - 4 for x in X]
    return sum(b - a for a, b in zip(d["A256"], d["A4096"])) / 4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--part1")
    ap.add_argument("--windows", type=int, default=24)
    a = ap.parse_args()
    ref = json.loads(pathlib.Path(a.part1).read_text())["models"] if a.part1 else {}
    vals = []
    for d in map(pathlib.Path, a.dirs):
        tok = {}
        for l in ["eng"] + X:
            for w in range(a.windows):
                p = d / f"{l}_{w:02d}.npz"
                if p.exists():
                    z = np.load(p)
                    tok[l, w] = {k: z[k] for k in z.files if k in ("A256.kl", "A4096.kl")}
        ws = [w for w in range(a.windows) if all((l, w) in tok for l in ["eng"] + X)]
        c = change(tok, ws)
        jk = np.array([change(tok, [w for w in ws if w != o]) for o in ws])
        se = math.sqrt((len(ws) - 1) / len(ws) * ((jk - jk.mean()) ** 2).sum())
        g = {l: math.log(mean_kl(tok, l, "A4096", "u16", ws) / mean_kl(tok, l, "A256", "u16", ws)) for l in ["eng"] + X}
        vals.append(c)
        line = f"{d.name}: windows {len(ws)}, change of delta {c:+.4f}, jackknife 95 % [{c - 2.07 * se:+.3f}, {c + 2.07 * se:+.3f}], ln KL growth " + " ".join(f"{k}:{v:+.3f}" for k, v in g.items())
        if d.name in ref:
            r = ref[d.name]
            ok = abs(r["change"]["total"][0] - c) < 1e-6 and all(abs(r["lnkl_change"][l]["total"][0] - g[l]) < 1e-6 for l in g)
            line += "  == part1.json" if ok else f"  DIFFERS from part1.json {r['change']['total'][0]:+.4f}"
        print(line)
    if len(vals) > 1:
        print("mean over models", round(float(np.mean(vals)), 4), "sd", round(float(np.std(vals, ddof=1)), 4))


if __name__ == "__main__":
    main()
