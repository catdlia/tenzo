"""KL per token and delta (bits) from the window sums written by kernel.py.

usage: python analyze.py DIR [--csv OUT]     DIR holds sums_<model>_<lang>.csv
"""
import argparse
import csv
import glob
import math
import os
from collections import defaultdict


def crossing(b, y, target):
    """Largest b where the piecewise linear curve (b, y) crosses `target` downwards.
    Returns (b, extrapolated). Outside the range the end segment is continued; nan if it does not fall."""
    for i in range(len(b) - 2, -1, -1):
        if y[i] >= target >= y[i + 1] and y[i] > y[i + 1]:
            return b[i] + (y[i] - target) / (y[i] - y[i + 1]) * (b[i + 1] - b[i]), False
    i = 0 if target > max(y) else len(b) - 2
    slope = (y[i + 1] - y[i]) / (b[i + 1] - b[i])
    if slope >= 0:
        return math.nan, True
    return b[i] + (target - y[i]) / slope, True


def delta(kl_ref, kl_lang, nodes, target_L):
    """kl_*: {L: KL per token}. delta = b_lang - b_ref at target = KL_ref(target_L)."""
    b = [math.log2(L) for L in nodes]
    t = math.log(kl_ref[target_L])
    b_ref, _ = crossing(b, [math.log(kl_ref[L]) for L in nodes], t)
    b_lang, ex = crossing(b, [math.log(kl_lang[L]) for L in nodes], t)
    return b_lang - b_ref, ex


def load(directory):
    s = defaultdict(lambda: [0.0, 0])
    for f in sorted(glob.glob(os.path.join(directory, "sums_*.csv"))):
        for r in csv.DictReader(open(f)):
            if r["L"]:
                a = s[r["model"], r["run"], r["lang"], int(r["L"])]
                a[0] += float(r["kl_sum"])
                a[1] += int(r["n_scored"])
    return {k: (v[0] / v[1], v[1]) for k, v in s.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--csv")
    a = ap.parse_args()
    kl = load(a.dir)
    if not kl:
        raise SystemExit("no sums_*.csv in " + a.dir)
    print("model run lang L n_scored KL/token")
    for k in sorted(kl):
        print(*k, kl[k][1], "%.6g" % kl[k][0])
    out = []
    for model, run in sorted({k[:2] for k in kl}):
        get = lambda lang: {k[3]: v[0] for k, v in kl.items() if k[:3] == (model, run, lang)}
        ref = get("eng")
        if not ref:
            continue
        for lang in ("ukr", "pol"):
            cur = get(lang)
            for nodes in ([8, 16, 32], [8, 16, 32, 64]):
                for tL in (16, 8):
                    if cur and all(L in ref and L in cur for L in nodes):
                        d, ex = delta(ref, cur, nodes, tL)
                        out.append([model, run, lang, tL, "-".join(map(str, nodes)), "%.4f" % d, int(ex)])
    print("\nmodel run lang target_L nodes delta_bits extrapolated")
    for r in out:
        print(*r)
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            csv.writer(f).writerows([["model", "run", "lang", "target_L", "nodes", "delta_bits", "extrapolated"]] + out)


if __name__ == "__main__":
    main()
