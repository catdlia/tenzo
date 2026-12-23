#!/usr/bin/env python3
"""Printed beside rule B4 and the siblings rule (their verdicts stay on rotation 0): the Gemma-2-9B trio on NTREX under rotation 0 and two independent sign sets (--rot-pre 1, 2), and with the window sums averaged over the three.
python3 scripts/bits_trio_rot.py  ->  results/2026-12-22_bits/trio_rotations.json"""
import csv
import json
import pathlib

import numpy as np

RES = pathlib.Path(__file__).resolve().parents[1] / "results" / "2026-12-22_bits"
MODELS, LANGS, LEVELS = ("gemma-2-9b-it", "mamaylm-9b", "bggpt-9b"), ("eng", "ukr", "pol", "bul"), (8, 11, 16, 23, 32)
BITS = np.log2(LEVELS)


def load(path):
    a = np.full((len(LANGS), len(LEVELS), 32, 2), np.nan)
    for r in csv.DictReader(open(path)):
        if r["corpus"] == "ntrex" and r["variant"] == "a" and r["scheme"][0] == "u" and int(r["scheme"][1:]) in LEVELS and r["lang"] in LANGS:
            a[LANGS.index(r["lang"]), LEVELS.index(int(r["scheme"][1:])), int(r["window"])] = float(r["kl"]), float(r["n"])
    assert not np.isnan(a).any(), path
    return a


X = {k: np.stack([load(RES / (f"data/{m}.legacy32" if k == 0 else f"data_rotpre/{m}.legacy32.rotpre{k}") / "windows.csv") for m in MODELS]) for k in (0, 1, 2)}
assert all((X[k][..., 1] == X[0][..., 1]).all() for k in X)
W = np.vstack([np.ones((1, 32)), np.random.default_rng(0).multinomial(32, np.full(32, 1 / 32), 10000)]).astype(float)


def delta(x):   # -> {model: {lang: vector over [point, resamples]}}
    y = np.log(np.einsum("mlsw,bw->mlsb", x[..., 0], W) / np.einsum("mlsw,bw->mlsb", x[..., 1], W))
    out = {}
    for i, m in enumerate(MODELS):
        t = y[i, 0, LEVELS.index(16)]
        out[m] = {}
        for j, g in enumerate(LANGS[1:], 1):
            v = np.empty(len(t))
            for b in range(len(t)):
                c = y[i, j, :, b]
                k = int(np.clip(np.sum(c > t[b]) - 1, 0, len(LEVELS) - 2))
                v[b] = BITS[k] + (t[b] - c[k]) / (c[k + 1] - c[k]) * (BITS[k + 1] - BITS[k]) - 4
            out[m][g] = np.clip(v, -1, 2)
    return out


def ci(v):
    lo, hi = np.quantile(v[1:], [0.025, 0.975])
    return dict(point=round(float(v[0]), 4), lo=round(float(lo), 4), hi=round(float(hi), 4))


res = {}
for name, x in [("rot0", X[0]), ("rotpre1", X[1]), ("rotpre2", X[2]), ("mean_of_three", sum(X.values()) / 3)]:
    d = delta(x)
    g, m, b = (d[k] for k in MODELS)
    u, v = b["ukr"] - m["ukr"], m["bul"] - b["bul"]
    res[name] = dict(delta={k: {s: round(float(q[0]), 4) for s, q in d[k].items()} for k in MODELS}, siblings_ukr=ci(u), siblings_bul=ci(v), siblings_mean=ci((u + v) / 2),
                     B4_mamaylm_ukr=ci(m["ukr"] - g["ukr"]), B4_mamaylm_pol=ci(m["pol"] - g["pol"]), B4_mamaylm_ukr_minus_pol=ci(m["ukr"] - g["ukr"] - m["pol"] + g["pol"]),
                     B4_bggpt_bul=ci(b["bul"] - g["bul"]), B4_bggpt_pol=ci(b["pol"] - g["pol"]), B4_bggpt_bul_minus_pol=ci(b["bul"] - g["bul"] - b["pol"] + g["pol"]))
json.dump(res, open(RES / "trio_rotations.json", "w"), indent=1)
for n, r in res.items():
    print("==", n, r["delta"])
    for k, q in r.items():
        if k != "delta":
            print(f"   {k:26s} {q['point']:+.3f} [{q['lo']:+.3f}, {q['hi']:+.3f}]")
