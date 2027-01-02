#!/usr/bin/env python3
"""Mistral-7B, Bielik-7B (Polish), LeoLM-7B (German), cache: changed tokens, KL and loss on the real text, every language, both corpora. Description after the data.
Usage: python3 untaught.py -> untaught.csv"""
import csv, pathlib, numpy as np
H = pathlib.Path(__file__).resolve().parent; W = np.vstack([np.ones(32), np.random.default_rng(0).multinomial(32, [1 / 32] * 32, 10000)])
t = {}
for m in ("mistral-7b", "bielik-7b", "leolm-7b"):
    for r in csv.DictReader(open(H.parent / f"data/{m}.legacy32/windows.csv")):
        if r["variant"] == "a" and not r["partner"] and r["scheme"] in ("u16", "u8") and r["corpus"] in ("ntrex", "wmt24pp"):
            t.setdefault((r["corpus"], r["scheme"], r["lang"], m), np.zeros((32, 4)))[int(r["window"])] = float(r["n"]), float(r["top1"]), float(r["kl"]), float(r["nq"]) - float(r["nfp"])
with open(H / "untaught.csv", "w", newline="") as fh:
    w = csv.writer(fh, lineterminator="\n"); w.writerow("corpus levels lang model tokens flips_pct lo95 hi95 kl_nats dnll_nats dnll_lo95 dnll_hi95".split())
    for k, v in sorted(t.items()):
        s = W @ v; f, d = 100 * s[:, 1] / s[:, 0], s[:, 3] / s[:, 0]; q = lambda x: np.quantile(x[1:], [.025, .975])
        w.writerow([*k, int(v[:, 0].sum()), f"{f[0]:.1f}", *(f"{x:.1f}" for x in q(f)), f"{s[0, 2] / s[0, 0]:.4f}", f"{d[0]:.4f}", *(f"{x:.4f}" for x in q(d))])
