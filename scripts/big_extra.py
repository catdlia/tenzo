#!/usr/bin/env python3
"""Descriptions beside the rules of results/2026-12-23_big (no verdicts): python scripts/big_extra.py RAW     RAW: bits/ (large models) and diag/ (repeat with 1e-7 noise)

  pairs    12B before and after adaptation: the drop of delta for the taught language, difference in differences (bits_support.d2)
  noise    the same model with a relative 1e-7 noise on the embeddings: shift of delta per language
  weights  Qwen3-14B: order of the seven languages for errors of the weights and of the cache (bits_weights.py, amendment D-A6)
"""
import csv
import json
import pathlib
import sys

import numpy as np

import big_analyze as G
import bits_analyze as A
import bits_support as S
import bits_weights as W

L = G.L
PAIRS = [("gemma-3-12b-it", "mamaylm-12b", "ukr", ()), ("nemo-12b", "pllum-12b", "pol", ("ces", "bul", "ukr"))]


def sums(path):
    s = {}
    for r in csv.DictReader(open(path)):
        s.setdefault(r["scheme"], []).append((float(r["kl_sum"]), int(r["n"])))
    return {k: np.array(v, float).T for k, v in s.items()}


def delta_csv(d, prefix, letter, C):
    """[draws] delta of the seven languages straight from the CSV files of a run, a second path beside windows.csv."""
    T = {x: sums(d / f"{prefix}_{x}.csv") for x in ("eng", *L)}
    kl = lambda x, q: (C @ T[x][f"{letter}{q}"][0]) / (C @ T[x][f"{letter}{q}"][1])
    en = kl("eng", 16)
    return {x: np.clip(A.b_at(en, np.log2(S.GRID), np.log(np.stack([kl(x, q) for q in S.GRID], -1)))[0] - 4, -1, 2) for x in L}


def main():
    raw = pathlib.Path(sys.argv[1])
    rng = np.random.default_rng(S.SEED)
    A.draws(rng)
    C = A.draws(rng)
    V = {}
    names = sorted({m for p in PAIRS for m in p[:2]})
    D = G.load(names, [G.OUT])[0]
    ready = [p for p in PAIRS if all(len(D.get(m, {})) == 7 for m in p[:2])]
    if ready:
        fam = {m: m for p in ready for m in p[:2]}
        V["pairs"] = S.d2(D, ready, fam)["by_pair"]
    for eps in sorted((raw / "diag").glob("*.eps1")):
        base = next((p for p in (raw / "bits" / eps.name.removesuffix(".eps1"), raw / "diag" / eps.name.removesuffix(".eps1")) if (p / "ntrex_tur.csv").exists()), None)
        if base and all((eps / f"ntrex_{x}.csv").exists() for x in ("eng", *L)):
            a, b = delta_csv(base, "ntrex", "u", C), delta_csv(eps, "ntrex", "u", C)
            d = {x: float(b[x][0] - a[x][0]) for x in L}
            V.setdefault("noise", {})[base.name] = dict(shift=d, mean_shift=float(np.mean(list(d.values()))), sd_between_languages=float(np.std(list(d.values()), ddof=1)), largest=max(d.values(), key=abs))
    q = raw / "bits/qwen3-14b.legacy32"
    if all((q / f"ntrexwq_{x}.csv").exists() for x in ("eng", *L)):
        w, k = delta_csv(q, "ntrexwq", "w", C), delta_csv(q, "ntrex", "u", C)
        a, b = (np.stack([v[x] for x in L]) for v in (w, k))
        r = W.corr(a.T, b.T)
        rank = lambda v: v[:, 0].argsort().argsort().astype(float)
        V["weights_qwen3_14b"] = dict(pearson=A.ci(r), spearman=float(W.corr(rank(a), rank(b))), delta_weights={x: A.ci(w[x]) for x in L}, delta_cache={x: A.ci(k[x]) for x in L})
    (G.OUT / "extra.json").write_text(json.dumps(V, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(V, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
