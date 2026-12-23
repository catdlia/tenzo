#!/usr/bin/env python3
"""Descriptive, not a rule: how KL per token at L=16 itself changed after adaptation (after / before), per language, for the D2 pairs.
delta is measured against the model's own English, so it can fall because English got worse; this table shows which side moved.
python3 scripts/bits_kl_change.py  ->  results/2026-12-22_support/kl_change.csv"""
import csv
import pathlib

import numpy as np

RES = pathlib.Path(__file__).resolve().parents[1] / "results"
PAIRS = [("tinyllama-1.1b", "qra-1b", "pol"), ("gemma-3-4b-it", "mamaylm-4b", "ukr"), ("gemma-3-4b-it", "bggpt-4b", "bul"), ("gemma-2-2b-it", "bggpt-2.6b", "bul"), ("llama-3.1-8b", "pllum-8b", "pol"), ("gemma-2-9b-it", "mamaylm-9b", "ukr"), ("gemma-2-9b-it", "bggpt-9b", "bul")]
LANGS = "eng deu ces pol bul ukr tur ell".split()


def load(model, corpus):
    s = {}
    for d in ("2026-12-22_bits", "2026-12-22_support"):
        for g in sorted((RES / d / "data").glob(f"{model}.*/windows.csv")):
            if ".rot" in g.parent.name:
                continue
            for r in csv.DictReader(open(g)):
                if r["corpus"] == corpus and r["variant"] == "a" and r["scheme"] == "u16":
                    s.setdefault(r["lang"], {})[int(r["window"])] = (float(r["kl"]), int(r["n"]))
    return {k: np.array([v[i] for i in sorted(v)]) for k, v in s.items()}


rows = []
for corpus in ("ntrex", "wmt24pp"):
    for a, b, own in PAIRS:
        A, B = load(a, corpus), load(b, corpus)
        if any(x not in A or x not in B for x in LANGS):
            print(corpus, a, b, "skipped: languages missing")
            continue
        # models x languages x windows x (kl, n); one resample of windows is shared by all languages and both models
        X = np.stack([np.stack([m[x] for x in LANGS]) for m in (A, B)])
        assert (X[0, ..., 1] == X[1, ..., 1]).all(), "token counts differ"
        n = X.shape[2]
        w = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), 10000).astype(float)
        f = lambda c: np.log(np.einsum("mlw,bw->bml", X[..., 0], c)[:, 1] / np.einsum("mlw,bw->bml", X[..., 0], c)[:, 0])
        pt, bs = f(np.ones((1, n)))[0], f(w)
        rest = [i for i, x in enumerate(LANGS) if x not in (own, "eng")]
        for name, p, q in [(x, pt[i], bs[:, i]) for i, x in enumerate(LANGS)] + [("mean_other_six", pt[rest].mean(), bs[:, rest].mean(1))]:
            lo, hi = np.quantile(q, [0.025, 0.975])
            rows.append([corpus, a, b, name, int(name == own), *(f"{np.exp(v):.3f}" for v in (p, lo, hi))])
with open(RES / "2026-12-22_support" / "kl_change.csv", "w", newline="") as g:
    wr = csv.writer(g, lineterminator="\n")
    wr.writerow(["corpus", "base", "adapted", "lang", "trained", "kl_after_over_before", "lo", "hi"])
    wr.writerows(rows)
for r in rows:
    if r[4] or r[3] in ("eng", "mean_other_six"):
        print(*r)
