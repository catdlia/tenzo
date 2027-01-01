#!/usr/bin/env python3
"""Power of a contrast of top-1 accuracy on real text between siblings (NTREX, the same 32 windows), from stored flips and NLL. No accuracy was measured.
SE: a flip changes accuracy only if it touches the right token; c = share of such flips (ASSUMED 0.4 and 0.6); tokens taken as independent, so the power is an upper estimate.
Expected effect, two routes, both ASSUMED: net share r of flips that turn right into wrong; or accuracy lost per nat of NLL, 0.10 and 0.15.
Usage: python3 power.py (two-sided 5 %)."""
import csv, math, pathlib
S = pathlib.Path(__file__).resolve().parents[1]
Phi = lambda z: .5 * (1 + math.erf(z / 2 ** .5))


def load(m):
    p = next(q for q in (S / f"data/{m}.legacy32/windows.csv", S.parent / f"2026-12-22_bits/data/{m}.legacy32/windows.csv") if q.exists())
    t = {}
    for r in csv.DictReader(open(p)):
        if (r["corpus"], r["variant"], r["partner"]) == ("ntrex", "a", ""):
            v = t.setdefault((r["scheme"], r["lang"]), [0, 0, 0])
            v[0] += float(r["n"]); v[1] += float(r["top1"]); v[2] += float(r["nq"]) - float(r["nfp"])
    return t


for tag, a, x, b, y in (("4B", "mamaylm-4b", "ukr", "bggpt-4b", "bul"), ("9B", "mamaylm-9b", "ukr", "bggpt-9b", "bul"), ("7B", "bielik-7b", "pol", "leolm-7b", "deu")):
    A, B = load(a), load(b)
    for s in ("u16", "u8"):
        did = lambda i: ((B[s, x][i] - A[s, x][i]) / A[s, x][0] + (A[s, y][i] - B[s, y][i]) / A[s, y][0]) / 2
        v = sum(T[s, l][1] / T[s, l][0] ** 2 for T in (A, B) for l in (x, y)) / 4
        for c in (.4, .6):
            se = (v * c) ** .5; pw = lambda e: f"{Phi(e / se - 1.96):.2f}"
            print(tag, {"u16": "4 bits", "u8": "3 bits"}[s], f"flips {100 * did(1):.2f} pp, NLL {did(2):.4f} | c={c} SE {100 * se:.2f} pp |", "r 0.05/0.10/0.15:", *(pw(r * did(1)) for r in (.05, .1, .15)), "| NLL 0.10/0.15:", *(pw(k * did(2)) for k in (.1, .15)))
