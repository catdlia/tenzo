#!/usr/bin/env python3
"""Beside the verdict of D-A7, no rule: order of languages under llama.cpp formats against our own weight grid (D-A6) and against the cache, per model; and Granite's fp16 run (failed gate) against its f32 run.
python3 scripts/bits_gguf_beside.py  ->  results/2026-12-22_support/gguf_beside.csv"""
import csv
import pathlib

import numpy as np

OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "2026-12-22_support"
LANGS = "deu ces pol bul ukr tur ell".split()
FORMATS = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K")


def half_log(d, skip=()):
    s = {}
    for x in ("eng", *LANGS):
        for r in csv.DictReader(open(OUT / "gguf" / d / f"ntrexgguf_{x}.csv")):
            if (x, int(r["window"])) not in skip:
                a = s.setdefault((r["scheme"], x), [0.0, 0])
                a[0], a[1] = a[0] + float(r["kl_sum"]), a[1] + int(r["n"])
    k = {q: v[0] / v[1] for q, v in s.items()}
    return {q: np.array([0.5 * np.log2(k[q, x] / k[q, "eng"]) for x in LANGS]) for q in FORMATS}


W = {(r["model"], r["lang"]): (float(r["delta_weights"]), float(r["delta_cache"])) for r in csv.DictReader(open(OUT / "weights.csv"))}
rows = []
for m in sorted({m for m, _ in W}):
    g = half_log(f"{m}.cuda")
    w, c = np.array([W[m, x] for x in LANGS]).T
    for q in FORMATS:
        rows.append([m, q, f"{np.corrcoef(g[q], w)[0, 1]:.4f}", f"{np.corrcoef(g[q], c)[0, 1]:.4f}", ""])
bad = {("bul", 28)}                                  # the window that overflowed in fp16, left out of both sides here
a, b = half_log("failed_granite-3.3-2b.cuda", bad), half_log("granite-3.3-2b.cuda", bad)
for r in rows:
    if r[0] == "granite-3.3-2b":
        r[4] = f"{np.abs(a[r[1]] - b[r[1]]).max():.4f}"
with open(OUT / "gguf_beside.csv", "w", newline="") as f:
    csv.writer(f, lineterminator="\n").writerows([["model", "format", "r_with_weight_grid", "r_with_cache", "max_shift_fp16_vs_f32"], *rows])
for q in FORMATS:
    print(q, "mean r with the weight grid %.3f, with the cache %.3f" % tuple(np.mean([[float(r[2]), float(r[3])] for r in rows if r[1] == q], 0)), "| Granite shift", next(r[4] for r in rows if r[1] == q and r[4]))
