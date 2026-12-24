#!/usr/bin/env python3
"""D-A14 finished on a second session (core, 24.12 20:56). Prints no KL value.
  da14_card.py same <meta.json of the first session>    exit 0 when torch and transformers here are the same
  da14_card.py cell <first dir> <new dir> <key>         tokens identical, fp NLL and KL at u16 of every window within 0.1 %"""
import csv
import json
import sys

import numpy as np

if sys.argv[1] == "same":
    import torch
    import transformers

    old = json.load(open(sys.argv[2]))["info"]
    now = {"torch": torch.__version__, "transformers": transformers.__version__}
    diff = {k: (old[k], v) for k, v in now.items() if old[k] != v}
    print("DA14CARD versions", f"DIFFER {diff}" if diff else f"same {now}")
    sys.exit(1 if diff else 0)

a, b, key = sys.argv[2:5]
x, y = np.load(f"{a}/{key}.npz"), np.load(f"{b}/{key}.npz")
tok = all(np.array_equal(x[k], y[k]) for k in ("target", "window", "pos"))
p, q = ({(r["window"], r["scheme"]): r for r in csv.DictReader(open(f"{d}/{key}.csv"))} for d in (a, b))


def worst(scheme, col):      # largest relative difference of one window, and of the sum over the windows
    w = [k for k in p if k[1] == scheme]
    return (max(abs(float(q[k][col]) / float(p[k][col]) - 1) for k in w),
            abs(sum(float(q[k][col]) for k in w) / sum(float(p[k][col]) for k in w) - 1))


same_rows = p.keys() == q.keys()
nll, kl = (worst("fp", "lp_fp_sum"), worst("u16", "kl_sum")) if same_rows else ((9, 9), (9, 9))
ok = tok and same_rows and max(nll + kl) <= 1e-3
print(f"DA14CARD {key}", "PASS" if ok else "FAIL", f"tokens_same={tok} nfp_rel {nll[0]:.1e} (sum {nll[1]:.1e}) kl16_rel {kl[0]:.1e} (sum {kl[1]:.1e})")
sys.exit(0 if ok else 1)
