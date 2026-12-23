#!/usr/bin/env python3
"""Gates G1-G5 of results/2026-12-23_big/PLAN.md from the CSV files of the runs: python scripts/big_gates.py OUT"""
import csv
import json
import math
import pathlib
import sys

import numpy as np

import bits_measure as B

ROOT = B.ROOT
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None


def raw(d, lang):
    s = {}
    for r in csv.DictReader(open(d / f"ntrex_{lang}.csv")):
        x = s.setdefault(r["scheme"], [0.0, 0])
        x[0] += float(r["kl_sum"]); x[1] += int(r["n"])
    return s


def committed(study, name, lang):
    s = {}
    for r in csv.DictReader(open(ROOT / f"results/2026-12-22_{study}/data/{name}/windows.csv")):
        if (r["corpus"], r["variant"], r["lang"]) == ("ntrex", "a", lang):
            x = s.setdefault(r["scheme"], [0.0, 0])
            x[0] += float(r["kl"]); x[1] += int(r["n"])
    return s


def delta(s):
    lv = [L for L in (8, 11, 16, 23, 32, 64) if all(f"u{L}" in s[x] for x in s)]
    kl = lambda x, L: s[x][f"u{L}"][0] / s[x][f"u{L}"][1]
    return {x: float(B.b_at(kl("eng", 16), np.log2(lv), np.log([kl(x, L) for L in lv]))[0]) - 4 for x in s if x != "eng"}


def cells(name, new, ref, tol, unit):
    want = ["u8", "u16", "u32"] + ([s for s in ref if s in ("u11", "u23", "u64") or s.startswith("ggml:q4_0")] if unit == "share" else [])
    ok = set(want) <= set(new) and set(want) <= set(ref)
    for sc in want if ok else ():
        a, b = new[sc][0] / new[sc][1], ref[sc][0] / ref[sc][1]
        d = 0.5 * math.log2(a / b) if unit == "bit" else a / b - 1
        good = abs(d) <= tol and new[sc][1] == ref[sc][1]
        ok &= good
        print(f"  {name} {sc[:9]:9s} KL {a:.6g} against {b:.6g}: {d:+.5f} {unit}, n {new[sc][1]} {'ok' if good else 'FAIL'}")
    return ok


def main():
    res = {}
    if (OUT / "compat").exists():
        d = OUT / "compat/llama-3.2-3b.legacy32"
        res["G1"] = all([cells(f"G1 {x}", raw(d, x), committed("bits", "llama-3.2-3b.legacy32", x), 0.03, "bit") for x in ("eng", "ukr")])
    if (OUT / "g2_stream").exists():
        res["G2"] = all([cells(f"G2 {x}", raw(OUT / "g2_stream/llama-3.2-3b.legacy32", x), raw(OUT / "g2_plain/llama-3.2-3b.legacy32", x), 0.01, "share") for x in ("eng", "ukr")])
        i = json.loads((OUT / "g2_stream/llama-3.2-3b.legacy32/meta.json").read_text())["runs"]["ntrex_eng"]
        res["G2"] &= 0 < i["resident_layers"] < i["layers"]
        print("  layers on the card", i["resident_layers"], "of", i["layers"])
    if (OUT / "g4").exists():
        res["G4"] = all([cells(f"G4 {x}", raw(OUT / "g4/gemma-3-4b-pt.legacy32", x), committed("bits", "gemma-3-4b-pt.legacy32", x), 0.03, "bit") for x in ("eng", "ukr")])
    for g, d, study, name, langs, tol in (("G3", "g3/pllum-8b.legacy32", "support", "pllum-8b.legacy32", ("eng", "ukr", "pol"), 0.03), ("G5", "g5/olmo-2-1b.legacy32", "bits", "olmo-2-1b.fp32", ("eng", "ukr", "ell"), 0.05)):
        if (OUT / d).exists():
            a, b = (delta(s) for s in ({x: raw(OUT / d, x) for x in langs}, {x: committed(study, name, x) for x in langs}))
            res[g] = all(abs(a[x] - b[x]) <= tol for x in a)
            print(f"  {g}", {x: (round(a[x], 4), round(b[x], 4), round(a[x] - b[x], 4)) for x in a})
    print({k: "PASS" if res.get(k) else "FAIL" if k in res else "MISSING" for k in ("G1", "G2", "G3", "G4", "G5")})
    ok = all(res.get(k) for k in ("G1", "G2", "G3", "G4"))                       # G5 only marks OLMo-2-13B
    print("GATES", "PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
