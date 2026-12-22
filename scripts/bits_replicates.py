#!/usr/bin/env python3
"""Amendment B-A1: spread of the OLMo-2-1B replicates (1e-7 noise, other rotations) on 4 windows.  python scripts/bits_replicates.py OUT.json main=DIR eps1=DIR ..."""
import json
import pathlib
import sys

import numpy as np

from bits_analyze import delta
from bits_g5 import committed
from bits_measure import LEVELS

out, runs = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
q4, K = "ggml:q4_0:q4_0:hada", {}
R = dict(q4_0_logp={}, curves={}, delta={})
for lang, old in (("eng", "en"), ("ukr", "uk")):
    D = {t: dict(np.load(pathlib.Path(p) / f"flores_{lang}.npz")) for t, p in runs.items()}
    m = {t: d["window"] < 4 for t, d in D.items()}
    lp = {t: d["lp"][list(d["schemes"]).index(q4), m[t]] for t, d in D.items() if not t.startswith("rot")}
    lp["committed"] = committed("ggml_q4_0_q4_0_hada", old, 4)
    names = list(lp)
    R["q4_0_logp"][lang] = {f"{a}~{b}": dict(median_abs=float(np.median(abs(lp[a] - lp[b]))), rms=float(np.sqrt(((lp[a] - lp[b]) ** 2).mean())), ln_rho=float(np.log(lp[a].sum() / lp[b].sum())))
                            for i, a in enumerate(names) for b in names[i + 1:]}
    for t, d in D.items():
        s = list(d["schemes"])
        w = (d["pos"] >= 0) & m[t]
        K[t, lang] = np.array([d["kl"][s.index(f"u{x}"), w].mean() for x in LEVELS])
        R["curves"][f"{t}_{lang}"] = {f"L{x}": float(v) for x, v in zip(LEVELS, K[t, lang])}
for t in runs:
    R["delta"][t] = {f"L{g}": float(delta(list(LEVELS), K[t, "eng"], K[t, "ukr"], g)[0]) for g in (16, 8, 4)}
pathlib.Path(out).write_text(json.dumps(R, indent=1) + "\n")
print(json.dumps({k: R[k] for k in ("q4_0_logp", "delta")}, indent=1))
