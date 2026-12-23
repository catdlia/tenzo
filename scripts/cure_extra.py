#!/usr/bin/env python3
"""Beside the rules L2-L5, own recount from the sums of fix, budget 5, NTREX and FLORES: G and share per model, ln KL of plan pairs (t interval over models), simple recipe K0, critic's forecast C8."""
import csv, io, sys, numpy as np
from recount_bits import git
R = sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-22-fix"; D = "results/2026-12-22_fix/data"; SL = ("ukr", "pol", "ces", "bul"); T = {2: 12.71, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447}
names = git("ls-tree", "-r", "--name-only", R, D).split(); BITS = {"u2": 2, "u4": 3, "u8": 4, "u16": 5, "u32": 6, "u64": 7, "u256": 9}
print("fix", git("rev-parse", "--short", R).strip())
def ti(n, v):
    if len(v) < 2: print(f"  {n}: {len(v)} model(s), not judged", v); return
    v = np.array(v); h = T[len(v)] * v.std(ddof=1) / len(v) ** .5; print(f"  {n}: {v.mean():+.3f} t [{v.mean() - h:+.3f}, {v.mean() + h:+.3f}], {len(v)} models, signs + in {(v > 0).sum()} |", " ".join(f"{x:+.3f}" for x in v))
for C, win in (("ntrex", range(16, 32)), ("flores", range(32))):
    W = {"first": {}, "simple": {}}
    for f in names:
        q = f.split("/")
        for k in W:
            if q[-1].startswith(f"{k}_{C}_") or (k == "first" and q[-1].startswith(f"test_{C}_") and f.replace("/test_", "/first_") not in names):
                for r in csv.DictReader(io.StringIO(git("show", f"{R}:{f}"))):
                    if int(r["window"]) in win: a = W[k].setdefault((q[3], r["lang"]), {}).setdefault(r["scheme"], [0., 0]); a[0] += float(r["kl_sum"]); a[1] += int(r["n"])
    def lk(k, m, l, s): a = W[k][m, l][s]; return np.log(a[0] / a[1])
    def g(m, l, s): return np.interp(-lk("first", m, l, s), [-lk("first", m, l, u) for u in BITS], list(BITS.values())) - 5
    ms = sorted({m for m, l in W["first"] if all((m, x) in W["first"] for x in (*SL, "eng"))}); print("==", C, *ms)
    for m in ms: print(f"  {m:16s} G English plan / own plan / share:", "  ".join(f"{l} {g(m, l, 'E@5'):+.3f}/{g(m, l, 'X@5'):+.3f}/{g(m, l, 'E@5') / g(m, l, 'X@5'):.2f}" for l in SL), f"| gain in ln KL: eng {lk('first', m, 'eng', 'u16') - lk('first', m, 'eng', 'E@5'):+.3f}, Slavic {np.mean([lk('first', m, l, 'u16') - lk('first', m, l, 'E@5') for l in SL]):+.3f}")
    av = lambda k, a, b, S=SL: [np.mean([lk(k, m, l, a) - lk(k, m, l, b) for l in S]) for m in sorted({m for m, l in W[k] if all((m, x) in W[k] and {a, b} <= set(W[k][m, x]) for x in S)})]
    ti("ln KL English plan minus own", av("first", "E@5", "X@5")); ti("ln KL mix without the language minus own", av("first", "N@5", "X@5")); ti("ln KL mix without the language minus English plan", av("first", "N@5", "E@5"))
    half = lambda m, l: np.mean([lk("first", m, l, f"E{i}@5") - lk("first", m, l, f"X{i}@5") for i in (1, 2)]); H = [m for m in ms if all({"E1@5", "E2@5", "X1@5", "X2@5"} <= set(W["first"][m, l]) for l in SL)]
    ti("EQUAL CALIBRATION VOLUME (halves), ln KL English plan minus own", [np.mean([half(m, l) for l in SL]) for m in H])
    for l in SL: ti(f"  the same, {l}", [half(m, l) for m in H])
    ti("the same in BITS, own plan minus English plan", [np.mean([g(m, l, f"X{i}@5") - g(m, l, f"E{i}@5") for l in SL for i in (1, 2)]) for m in H])
    print("  models with K0:", *sorted({m for m, l in W["simple"]}))
    for S, n in ((SL, "Slavic"), (("eng",), "English")):
        for a, b in (("K0@5", "E@5"), ("K0@5", "splitE@5"), ("E@5", "splitE@5"), ("K0@5", "u16"), ("E@5", "u16")): ti(f"{n} ln KL {a} minus {b}", av("simple", a, b, S))
