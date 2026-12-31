#!/usr/bin/env python3
"""Verdict of the 4B siblings perturbation test (PLAN §27, 31.12 15:38 / 15:54).

Input: JSON written by results/2026-12-25_ds/ulp_siblings/analyze_ulp_siblings.py
(commit 38cedaf0) with --root <raw/ulp_windows of agent2/2026-12-24-agy @2d5b282b>.
Usage: verdict.py analysis.json   ->  effects.csv next to this file, rule on stdout.
"""
import csv, json, pathlib, sys

d = json.load(open(sys.argv[1]))
old = d["gate_old_cache_siblings"]["reproduced"]
rows = []
for corpus in ("ntrex", "wmt24pp"):
    g = d["groups"][f"4b_{corpus}"]
    assert g["gate"]["ok"], corpus
    for measure, by_var in g["effects"].items():
        for var, e in by_var.items():
            for t in ("ukr", "bul", "mean"):
                rows.append([corpus, measure, var, t] + [e[t][k] for k in ("point", "lo", "hi")])
    dl = [r for r in rows if r[0] == corpus and r[1] == "delta16"]
    assert len(dl) == 18
    print(corpus, "PASS" if all(r[5] > 0 for r in dl) else "FAIL",
          "extrapolated:", [v["extrapolated"] for v in g["effects"]["delta16"].values()])
    for t in ("ukr", "bul", "mean"):
        s = [r for r in dl if r[3] == t]
        o = next(r[4] for r in s if r[2] == "orig")
        print(f"  {t}: old {old['4b '+corpus][t]['point'] if '4b '+corpus in old else old['4b'][corpus][t]['point']:.3f}"
              f" orig {o:.3f} points {min(r[4] for r in s):.3f}..{max(r[4] for r in s):.3f}"
              f" min lower {min(r[5] for r in s):.3f} max |shift from orig| {max(abs(r[4]-o) for r in s):.3f}")
with open(pathlib.Path(__file__).parent / "effects.csv", "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["corpus", "measure", "variant", "term", "point", "lo95", "hi95"])
    w.writerows([r[:4] + [f"{x:.6f}" for x in r[4:]] for r in rows])
