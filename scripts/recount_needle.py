#!/usr/bin/env python3
"""Own recount of L-A5 (needle task, Qwen3-4B) from the per-answer table of long bb00554: paired bootstrap over contexts, t interval, verdicts T1-T3."""
import csv, io, subprocess, numpy as np
from scipy.stats import t
R = "bb00554"; txt = subprocess.run(["git", "show", R + ":results/2026-12-22_long/data/cure_qwen3-4b/scores.csv"], capture_output=True, text=True, check=True).stdout
S = {}
for r in csv.DictReader(io.StringIO(txt)):
    l, c = r["run"].split("_", 1)
    if r["type"] in ("mk", "mv"): S.setdefault((l, c, r["type"]), {}).setdefault(int(r["context"]), []).append(float(r["official"]))
C = sorted({c for _, c, _ in S}); L = ("en", "pl", "uk", "cs"); n = 100; w = np.random.default_rng(23).multinomial(n, np.ones(n) / n, 20000) / n
A = {}
for l in L:
    for c in C:
        mk, mv = S[l, c, "mk"], S[l, c, "mv"]; assert len(mk) == len(mv) == n and {len(v) for v in mk.values()} == {4} and {len(v) for v in mv.values()} == {1}, (l, c)
        A[l, c] = np.array([50 * np.mean(mk[k]) + 50 * mv[k][0] for k in sorted(mk)])
print("long", R, "| contexts", n, "| points of accuracy, half MK half MV")
for c in C: print(f"  {c:10s}", *(f"{l} {A[l, c].mean():.1f}" for l in L), f"mean {np.mean([A[l, c].mean() for l in L]):.1f}")
def d(a, b, ls=L):
    x = np.mean([A[l, a] - A[l, b] for l in ls], 0); lo, hi = np.percentile(w @ x, [2.5, 97.5]); h = t.ppf(.975, n - 1) * x.std(ddof=1) / n ** .5; return x.mean(), lo, hi, x.mean() - h, x.mean() + h
def show(nm, a, b):
    print(f"{nm}: all {d(a, b)[0]:+.1f} [{d(a, b)[1]:+.1f}, {d(a, b)[2]:+.1f}] t [{d(a, b)[3]:+.1f}, {d(a, b)[4]:+.1f}] |", "; ".join("{} {:+.1f} [{:+.1f}, {:+.1f}]".format(l, *d(a, b, (l,))[:3]) for l in L)); return d(a, b)
up = lambda x: "confirmed" if x[1] > 0 and x[0] >= 2 else "less than 2 points" if x[2] < 2 else "undetermined"
print("T1:", up(show("plan - q5_0", "plan-en55", "q5_0"))); print("T2:", up(show("recipe - q4_0", "plan-k0", "q4_0")))
x = show("recipe - plan", "plan-k0", "plan-en55"); print("T3:", "not worse by 2" if x[1] > -2 else "worse" if x[2] < 0 else "undetermined")
show("recipe - control layer 18", "plan-k0", "plan-k18"); show("recipe - q5_0", "plan-k0", "q5_0"); show("q5_0 - f16", "q5_0", "f16"); show("q4_0 - f16", "q4_0", "f16"); show("recipe - f16", "plan-k0", "f16")
g = lambda ls: np.mean([A[l, "plan-k0"] - A[l, "q4_0"] for l in ls], 0)
x = g(("pl", "uk", "cs")) - g(("en",)); print("recipe gain, Slavic minus English {:+.1f} [{:+.1f}, {:+.1f}]".format(x.mean(), *np.percentile(w @ x, [2.5, 97.5])))
