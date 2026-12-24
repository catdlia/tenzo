#!/usr/bin/env python3
"""Gates of order D-A11 (core, 24 Dec) for one model: exactly 14 runs of 32 windows, npz hashes, KL finite and falling with L in
every file, the eager check at most 1e-3. Prints PASS or FAIL and the failing keys, never a KL value. Same file on the VM and on the laptop.
    da11_gates.py <bits dir> <model>"""
import collections
import csv
import hashlib
import json
import math
import pathlib
import sys

CORPORA = (("revces", ("ces",)), ("revdeu", ("deu",)), ("revtur", ("tur",)), ("fwd18", ("ces", "deu", "tur")), ("revpol", ("pol",)), ("revukr", ("ukr",)))
KEYS = {f"{c}_{x}" for c, xs in CORPORA for x in ("eng", *xs)}
LEVELS = ("u8", "u11", "u16", "u23", "u32", "u64")

model = sys.argv[2]
d = pathlib.Path(sys.argv[1]).expanduser() / f"{model}.{'fp32' if model == 'tinyllama-1.1b' else 'legacy32'}"
runs = json.loads((d / "meta.json").read_text())["runs"]
bad, worst = [], 0.0
if set(runs) != KEYS:
    bad.append(f"keys: missing {sorted(KEYS - set(runs))} extra {sorted(set(runs) - KEYS)}")
for k, v in sorted(runs.items()):
    e = v.get("eager_max_abs_dlp")
    if e is None or not e <= 1e-3:
        bad.append(f"{k}: eager {e}")
    else:
        worst = max(worst, e)
    if v.get("windows") != 32:
        bad.append(f"{k}: windows {v.get('windows')}")
    if hashlib.sha256((d / f"{k}.npz").read_bytes()).hexdigest() != v.get("npz_sha256"):
        bad.append(f"{k}: npz hash")
    kl, n, w, finite = collections.Counter(), collections.Counter(), collections.defaultdict(set), True
    for r in csv.DictReader(open(d / f"{k}.csv")):
        x = float(r["kl_sum"])
        finite &= math.isfinite(x)
        kl[r["scheme"]] += x
        n[r["scheme"]] += int(r["n"])
        w[r["scheme"]].add(r["window"])
    if not finite:
        bad.append(f"{k}: KL not finite")
    if any(len(w[s]) != 32 for s in ("fp", *LEVELS)):
        bad.append(f"{k}: not 32 windows in every scheme")
    elif not all(kl[a] / n[a] > kl[b] / n[b] for a, b in zip(LEVELS, LEVELS[1:])):
        bad.append(f"{k}: KL does not fall with L")
print("DA11GATE", model, "FAIL" if bad else "PASS", "runs", len(runs), "worst eager %.2e" % worst, *bad[:6])
sys.exit(bool(bad))
