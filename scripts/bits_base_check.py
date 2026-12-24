#!/usr/bin/env python3
"""Rule of 23.12 in PLAN.md: may the committed Mistral-7B rows stay the base of pairs whose adapted models were measured on another card?

    python scripts/bits_base_check.py NEW_DIR [OLD_DIR]      directories with windows.csv; prints the shift of delta at L=16 (NTREX) for pol, deu, ukr
The base stays when no language moves by more than 0.03 bits; otherwise the new card measures the whole base.
"""
import csv
import pathlib
import sys

import numpy as np

GRID = (8, 11, 16, 23, 32)
OLD = pathlib.Path(__file__).resolve().parents[1] / "results/2026-12-22_support/data/mistral-7b.legacy32"


def delta(d, langs=("pol", "deu", "ukr")):
    k = {}
    for r in csv.DictReader(open(pathlib.Path(d) / "windows.csv")):
        if r["corpus"] == "ntrex" and r["variant"] == "a" and not r["partner"] and r["scheme"] in [f"u{L}" for L in GRID]:
            a = k.setdefault((r["lang"], int(r["scheme"][1:])), {})
            assert r["window"] not in a, (d, r["lang"], r["scheme"], r["window"])
            a[r["window"]] = float(r["kl"]), int(r["n"])
    out, b = {}, np.log2(GRID)
    for x in langs:
        assert all(len(k[y, L]) == 32 for y in ("eng", x) for L in GRID), (d, x)
        assert all(k[x, 16][w][1] == v[1] for L in GRID for w, v in k[x, L].items())
        c, e = (np.log([sum(v[0] for v in k[y, L].values()) / sum(v[1] for v in k[y, L].values()) for L in GRID]) for y in (x, "eng"))
        i = int(np.clip((c > e[2]).sum() - 1, 0, len(GRID) - 2))
        out[x] = float(np.clip(b[i] + (e[2] - c[i]) / (c[i + 1] - c[i]) * (b[i + 1] - b[i]) - 4, -1, 2)), {w: v[1] for w, v in k[x, 16].items()}
    return out


if __name__ == "__main__":
    new, old = delta(sys.argv[1]), delta(sys.argv[2] if len(sys.argv) > 2 else OLD)
    assert all(new[x][1] == old[x][1] for x in new), "the token counts differ"
    s = {x: new[x][0] - old[x][0] for x in new}
    print({x: f"{old[x][0]:+.4f} -> {new[x][0]:+.4f}, shift {v:+.4f}" for x, v in s.items()})
    print("the base stays" if max(map(abs, s.values())) <= 0.03 else "measure the whole base on the new card")
