#!/usr/bin/env python3
"""Card check: python scripts/big_card.py OLD_RUN NEW_RUN LANGS     shift of delta(L=16, NTREX) of the same model between two runs; only shifts are printed. Tolerance 0.03 bit."""
import csv
import math
import sys

LV = (8, 11, 16, 23, 32, 64)


def sums(d, x):
    k, n = {}, {}
    for r in csv.DictReader(open(f"{d}/ntrex_{x}.csv")):
        k[r["scheme"]], n[r["scheme"]] = k.get(r["scheme"], 0) + float(r["kl_sum"]), n.get(r["scheme"], 0) + int(r["n"])
    return {s: k[s] / n[s] for s in k}, n["u16"]


def delta(d, x):
    e, y, b = math.log(sums(d, "eng")[0]["u16"]), [math.log(sums(d, x)[0][f"u{q}"]) for q in LV], [math.log2(q) for q in LV]
    i = min(max([j for j in range(6) if y[j] > e] or [0]), 4)
    return b[i] + (e - y[i]) * (b[i + 1] - b[i]) / (y[i + 1] - y[i])


old, new, langs = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
bad = []
print("eng: KL16 ratio %.4f" % (sums(new, "eng")[0]["u16"] / sums(old, "eng")[0]["u16"]))
for x in langs:
    (a, na), (b, nb) = sums(old, x), sums(new, x)
    s = delta(new, x) - delta(old, x)
    print(f"{x}: tokens equal {na == nb}, KL16 ratio {b['u16'] / a['u16']:.4f}, shift of delta {s:+.4f}")
    bad += [] if na == nb and abs(s) <= 0.03 else [x]
print("CARD FAIL" if bad else "CARD PASS", bad or "")
