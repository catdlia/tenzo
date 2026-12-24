#!/usr/bin/env python3
"""Runs of tenzo-l4 (results/2026-12-23_big/vm/seven.sh): python scripts/big_seven_collect.py RAW [DST]     RAW: ~/tenzo-l4-sync/big/out
Every corpus with all eight languages goes through the gate of the model and is reduced to DST/<model>.legacy32 (default data_7b/); unfinished corpora are only named. No surcharge is printed."""
import csv
import json
import pathlib
import sys
import tempfile

import numpy as np

import bits_analyze as A

KEYS = ("eng", "deu", "ces", "pol", "bul", "ukr", "tur", "ell")
GRID = (8, 11, 16, 23, 32, 64)
raw = pathlib.Path(sys.argv[1])
dst = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else pathlib.Path(__file__).resolve().parents[1] / "results/2026-12-23_big/data_7b"
for d in sorted(raw.glob("*.legacy32")):
    if not (d / "meta.json").exists():
        print(f"{d.name}: nothing yet")
        continue
    runs, good = json.loads((d / "meta.json").read_text())["runs"], []
    for c in ("ntrex", "wmt24pp"):
        have = [x for x in KEYS if f"{c}_{x}" in runs and (d / f"{c}_{x}.npz").exists() and (d / f"{c}_{x}.csv").exists()]
        if len(have) < 8:
            print(f"{d.name} {c}: {len(have)} of 8 languages, left out")
            continue
        bad = []
        for x in KEYS:
            k, n = {}, {}
            for r in csv.DictReader(open(d / f"{c}_{x}.csv")):
                k[r["scheme"]], n[r["scheme"]] = k.get(r["scheme"], 0) + float(r["kl_sum"]), n.get(r["scheme"], 0) + int(r["n"])
            e, y = runs[f"{c}_{x}"], [k[f"u{q}"] / n[f"u{q}"] for q in GRID]
            if not (e["windows"] == 32 and e["eager_mean_kl"] <= 1e-8 and abs(k["noq"] / k["u16"]) <= 1e-6 and all(np.diff(y) < 0)):
                bad.append(f"{x}: eager {e['eager_mean_kl']:.1e}, noq/KL16 {k['noq'] / k['u16']:.1e}, falls {bool(all(np.diff(y) < 0))}")
        print(f"{d.name} {c}: GATE {'FAILED ' + str(bad) if bad else 'PASS'}")
        good += [] if bad else [c]
    if good:
        with tempfile.TemporaryDirectory() as t:
            t = pathlib.Path(t) / d.name
            t.mkdir()
            for f in d.iterdir():
                if f.name == "meta.json" or f.name.split("_")[0] in good:
                    (t / f.name).symlink_to(f)
            A.reduce_model(t, dst / d.name)
        print(f"{d.name}: written to {dst / d.name}")
