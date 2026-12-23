#!/usr/bin/env python3
"""Condition 3 of the older 8-page rule (paper/outline_v3.md, D6 reading): delta of the worst known language minus delta of the best known one, median over the models of new families, threshold 0.25. Known = NLL per character against English."""
import numpy as np, predict_surcharge as Q
from recount_d6 import SEEN
c = Q.cells("origin/claude/2026-12-22-bits"); out = {}
for m in sorted({r[1] for r in c}):
    v = [r for r in c if r[1] == m]; f = v[0][0]
    if len(v) < 7: print("incomplete:", m, len(v)); continue
    w, b = max(v, key=lambda r: r[4]), min(v, key=lambda r: r[4]); d = w[3] - b[3]; new = f not in SEEN; out.setdefault(new, {})[m] = d; print(f"{'new ' if new else 'seen'} {f:11s} {m:42s} worst {w[2]} best {b[2]} difference {d:+.3f}")
z = np.array(list(out[True].values())); print(f"median over {len(z)} new models {np.median(z):+.3f}; threshold 0.25:", "met" if np.median(z) >= .25 else "NOT met")
