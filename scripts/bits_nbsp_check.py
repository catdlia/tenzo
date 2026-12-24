#!/usr/bin/env python3
"""Description after the data (24.12): do D-A6 and D-A7 depend on Polish and Czech, whose NTREX windows hold 626 and 334 no-break spaces?

    python scripts/bits_nbsp_check.py       writes results/2026-12-22_support/nbsp_check.json
"""
import json
import sys

import numpy as np

import bits_support as B

ALL = tuple(B.LANGS)
import bits_da13 as T      # noqa: E402
import bits_gguf as F      # noqa: E402
import bits_weights as W   # noqa: E402

C = F.windows()
ms = F.cache_models(F.SIX)
gg = F.read(B.OUT / "gguf", "cuda")
wq = {m: T.weight_sums(m, sys.argv[1] if len(sys.argv) > 1 else B.OUT / "wq") for m in F.SIX}
prec = lambda m: F.PRECISION.get(m, "legacy32")
half = lambda s, x: F.half_log((C @ s[x][F.MAIN][0]) / (C @ s[x][F.MAIN][1]), (C @ s["eng"][F.MAIN][0]) / (C @ s["eng"][F.MAIN][1]))
out = {}
show = lambda q: "{point:+.2f} [{lo:+.2f}, {hi:+.2f}]".format(**q)
sets = {"all seven": ALL, "without Polish and Czech": tuple(x for x in ALL if x not in ("pol", "ces"))}
sets.update({f"without two others: {a}, {b}": tuple(x for x in ALL if x not in (a, b)) for i, a in enumerate(ALL) for b in ALL[i + 1:] if (a, b) != ("pol", "ces")})
K = {m: {x: B.delta16(ms[m], "ntrex", x, C)[0] for x in ALL} for m in F.SIX}
G = {m: {x: half(gg[m][0], x) for x in ALL} for m in F.SIX}
Q = {m: {x: T.delta(wq[m], x, C, "per_token") for x in ALL} for m in F.SIX if wq[m]}
for name, langs in sets.items():
    st = lambda D, k: np.stack([[D[m][x] for x in langs] for m in k])
    r = {"Q4_K_M against cache": W.order(st(G, F.SIX), st(K, F.SIX))}
    if len(Q) == 6:
        r["quantized weights against cache"] = W.order(st(Q, F.SIX), st(K, F.SIX))
    out[name] = r
for k in out["all seven"]:
    o = {n: v[k] for n, v in out.items()}
    rest = sorted(v["lo"] for n, v in o.items() if n.startswith("without two"))
    print(k, "| all", show(o["all seven"]), "| without PL, CS", show(o["without Polish and Czech"]), "spearman", [round(v, 2) for v in o["without Polish and Czech"]["spearman"]], "| any other two languages out: lower bound from %.2f to %.2f" % (rest[0], rest[-1]))
(B.OUT / "nbsp_check.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
