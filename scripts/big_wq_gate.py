#!/usr/bin/env python3
"""Gates of the weight stage on the 9B trio (core, 23 Dec 18:38), no surcharge is printed: python scripts/big_wq_gate.py WQ_DIR NTREX_DIR LANGS MODEL ...
KL falls with the number of levels in every language; tokens and NLL per window are those of the ntrex stage; 32 windows."""
import csv
import json
import pathlib
import sys

LV = (8, 11, 16, 23, 32, 64)


def read(path, letter):
    t = {}
    for r in csv.DictReader(open(path)):
        if r["scheme"][0] == letter and r["scheme"][1:].isdigit():
            t.setdefault(int(r["scheme"][1:]), {})[int(r["window"])] = float(r["kl_sum"]), int(r["n"]), float(r["lp_fp_sum"])
    return t


wq, ref, langs, bad = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3].split(","), []
for m in sys.argv[4:]:
    runs = json.loads((wq / f"{m}.legacy32/meta.json").read_text())["runs"]
    for x in langs:
        a, b = read(wq / f"{m}.legacy32/ntrexwq_{x}.csv", "w"), read(ref / f"{m}.legacy32/ntrex_{x}.csv", "u")
        full = set(a) == set(LV) and all(set(a[q]) == set(range(32)) for q in LV)
        kl = [sum(v[0] for v in a[q].values()) for q in LV] if full else []
        same = full and all(a[q][w][1] == b[16][w][1] for q in LV for w in range(32))
        nll = max(abs(a[16][w][2] / b[16][w][2] - 1) for w in range(32)) if full else float("nan")
        ok = full and same and nll < 1e-4 and all(p > q for p, q in zip(kl, kl[1:])) and runs[f"ntrexwq_{x}"]["windows"] == 32
        print(f"{m} {x}: windows {len(a.get(16, {}))}, same tokens {same}, NLL against ntrex {nll:.1e}, falls {ok}, {runs[f'ntrexwq_{x}']['seconds']:.0f} s {'ok' if ok else 'FAIL'}")
        bad += [] if ok else [(m, x)]
print("GATE FAILED" if bad else "GATE PASS", bad or "")
sys.exit(bool(bad))
