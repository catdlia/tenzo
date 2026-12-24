#!/usr/bin/env python3
"""Who pays, in BOTH measures for cache and weights: the change of the taught language in its own model and in the sibling, against the base.
raw      = half log2 of KL per token at 16 levels, no English in it; anchored = surcharge, bits above 4 for the KL that English of the SAME model has at 16 levels.
Description. The scripts of core were not opened. Usage: recount_who_pays.py"""
import numpy as np, sibling_table as T
from sibling_table import cache, weights, sur, ix, B, G, S
def raw(t): return {l: np.log(t[l, 16][ix, 1].sum(1) / t[l, 16][ix, 0].sum(1)) / np.log(4) for l in T.CODE if (l, 16) in t and np.isfinite(t[l, 16]).all()}
def main():
    q = lambda v: f"{v[0]:+.2f} [{np.nanpercentile(v[1:], 2.5):+.2f}, {np.nanpercentile(v[1:], 97.5):+.2f}]"
    c9, c7, c4 = (G, "results/2026-12-23_big/data_9b"), (B, f"{S}/data"), (B, f"{S}/data"); w = (B, f"{S}/wq_siblings"); w7 = (G, "results/2026-12-23_big/wq_7b")
    R = [(f"{n} cache {c}", *(cache(src, m, c) for m in ms), la, lb) for n, src, ms, la, lb in (("4B, IT base", c4, ("gemma-3-4b-it", "mamaylm-4b", "bggpt-4b"), "ukr", "bul"), ("9B", c9, ("gemma-2-9b-it", "mamaylm-9b", "bggpt-9b"), "ukr", "bul"), ("7B", c7, ("mistral-7b", "bielik-7b", "leolm-7b"), "pol", "deu")) for c in ("ntrex", "wmt24pp")]
    R += [("9B weights ntrex", *(weights(w, m) for m in ("gemma-2-9b-it", "mamaylm-9b", "bggpt-9b")), "ukr", "bul"), ("7B weights ntrex", *(weights(w7, m) for m in ("mistral-7b", "bielik-7b", "leolm-7b")), "pol", "deu")]
    for name, base, a, b, la, lb in R:
        print("==", name)
        for k, f in (("raw", raw), ("anchored", sur)):
            x, y, z = f(base), f(a), f(b); own = -((y[la] - x[la]) + (z[lb] - x[lb])) / 2; oth = ((z[la] - x[la]) + (y[lb] - x[lb])) / 2
            print(f"  {k:8s} own fall {q(own)} | rise in the sibling {q(oth)} | effect {q(own + oth)} | share of the own fall {own[0] / (own + oth)[0]:.2f} [{np.nanpercentile((own / (own + oth))[1:], 2.5):.2f}, {np.nanpercentile((own / (own + oth))[1:], 97.5):.2f}] | by language own {-(y[la] - x[la])[0]:+.2f} {-(z[lb] - x[lb])[0]:+.2f} sibling {(z[la] - x[la])[0]:+.2f} {(y[lb] - x[lb])[0]:+.2f}")
            if k == "raw": print("           other languages against the base, first and second model:", " ".join(f"{T.CODE[l]} {(y[l] - x[l])[0]:+.2f}/{(z[l] - x[l])[0]:+.2f}" for l in T.CODE if l in x and l in y and l not in (la, lb)))

if __name__ == "__main__": main()
