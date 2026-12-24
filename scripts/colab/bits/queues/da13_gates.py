#!/usr/bin/env python3
"""Gates of order D-A13 (core, 24 Dec) for one model and one stage: 32 windows, npz hash, KL finite and falling with L, the eager
check below 1e-3 (the ids hashes are checked by bits_measure.py itself); for the weights stage the unquantized NLL of every window
equals the cache of the same model (own files of this run, else the committed windows.csv; 1e-4 relative, seen before: 1e-6).
Prints PASS or FAIL and the failing keys, never a KL value.
    da13_gates.py <out dir> <model> <ntrex|wmt24pp|ntrexwq> <langs> [own cache bits dir] [committed data dir]"""
import collections
import csv
import hashlib
import json
import math
import pathlib
import sys

out, model, corpus, langs = sys.argv[1:5]
own = pathlib.Path(sys.argv[5]).expanduser() if len(sys.argv) > 5 else None
committed = pathlib.Path(sys.argv[6]).expanduser() if len(sys.argv) > 6 else None
d = pathlib.Path(out).expanduser() / f"{model}.legacy32"
pre = "w" if corpus == "ntrexwq" else "u"
levels = [f"{pre}{L}" for L in (8, 11, 16, 23, 32, 64)]
runs = json.loads((d / "meta.json").read_text())["runs"]
bad, worst, lp_worst, lp_from = [], 0.0, 0.0, set()


def cache(lang):
    """{window: log-probability sum of the unquantized model on the NTREX window} or None"""
    f = own / f"{model}.legacy32" / f"ntrex_{lang}.csv" if own else None
    if f and f.exists():
        lp_from.add("own")
        return {int(r["window"]): float(r["lp_fp_sum"]) for r in csv.DictReader(open(f))}
    f = committed / f"{model}.legacy32" / "windows.csv" if committed else None
    if f and f.exists():
        c = {int(r["window"]): -float(r["nfp"]) for r in csv.DictReader(open(f))
             if (r["corpus"], r["variant"], r["lang"], r["scheme"]) == ("ntrex", "a", lang, "fp")}
        if c:
            lp_from.add("committed")
            return c


for x in langs.split(","):
    k = f"{corpus}_{x}"
    v = runs.get(k)
    if v is None:
        bad.append(f"{k}: not measured")
        continue
    e = v.get("eager_max_abs_dlp")
    if e is None or not e < 1e-3:
        bad.append(f"{k}: eager {e}")
    else:
        worst = max(worst, e)
    if v.get("windows") != 32:
        bad.append(f"{k}: windows {v.get('windows')}")
    if hashlib.sha256((d / f"{k}.npz").read_bytes()).hexdigest() != v.get("npz_sha256"):
        bad.append(f"{k}: npz hash")
    kl, n, w, lp, finite = collections.Counter(), collections.Counter(), collections.defaultdict(set), {}, True
    for r in csv.DictReader(open(d / f"{k}.csv")):
        q = float(r["kl_sum"])
        finite &= math.isfinite(q) and math.isfinite(float(r["lp_fp_sum"]))
        kl[r["scheme"]] += q
        n[r["scheme"]] += int(r["n"])
        w[r["scheme"]].add(r["window"])
        lp[int(r["window"])] = float(r["lp_fp_sum"])
    if not finite:
        bad.append(f"{k}: not finite")
    if any(len(w[s]) != 32 for s in levels):
        bad.append(f"{k}: not 32 windows in every scheme")
    elif not all(kl[a] / n[a] > kl[b] / n[b] for a, b in zip(levels, levels[1:])):
        bad.append(f"{k}: KL does not fall with L")
    if corpus == "ntrexwq":
        c = cache(x)
        if c is None:
            bad.append(f"{k}: no cache to compare with")
        else:
            diff = max(abs(lp[i] / c[i] - 1) for i in lp)
            lp_worst = max(lp_worst, diff)
            if not diff <= 1e-4:
                bad.append(f"{k}: NLL differs from the cache by {diff:.1e}")
extra = "lp_fp against cache (%s) %.1e" % ("+".join(sorted(lp_from)), lp_worst) if corpus == "ntrexwq" else ""
print("DA13GATE", model, corpus, "FAIL" if bad else "PASS", "langs", len(langs.split(",")), "worst eager %.2e" % worst, extra, *bad[:6])
sys.exit(bool(bad))
