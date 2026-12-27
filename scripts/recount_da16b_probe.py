#!/usr/bin/env python3
"""Own recount of the D-A16b probe (support PLAN.md, section 26, rule of section 20 as amended 25.12 02:42): UK-0 on Qwen3-1.7B-Base, FLORES only.
did(run) = fall of the UK surcharge against the base minus the mean fall of the other six languages (BG, CS, DE, EL, PL, TR); per token, L=16 English anchor.
One bootstrap draw over the 32 windows shared by all models and languages, default_rng(0), 10000. did(50M) >= 0.10 (point) -> main runs, else stop.
Code, verdict and PLAN entry of core were not opened before this number.
    python3 scripts/recount_da16b_probe.py [REF] > results/paper/recount_da16b_probe.txt"""
import csv, io, sys, numpy as np
from recount_bits import git, crossing
REF = sys.argv[1] if len(sys.argv) > 1 else "5ed9e875"; P = "results/2026-12-22_req/core_da16b/measure/probe"
LV = (8, 11, 16, 23, 32, 64); OTHER = ("bul", "ces", "deu", "ell", "pol", "tur")
rng = np.random.default_rng(0); ix = np.vstack([np.arange(32), rng.integers(0, 32, (10000, 32))])
ci = lambda v: np.nanpercentile(v[1:], [2.5, 97.5]); q = lambda v: f"{v[0]:+.3f} [{ci(v)[0]:+.3f}, {ci(v)[1]:+.3f}]"
def load(m):
    A = {}
    for r in csv.DictReader(io.StringIO(git("show", f"{REF}:{P}/{m}/windows.csv"))): A.setdefault((r["corpus"], r["lang"], r["scheme"]), {})[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]))
    return {k: np.array([v[i] for i in range(32)]) for k, v in A.items()}
def lk(t, l, x): s = t["flores", l, f"u{x}"][ix]; return np.log(s[..., 1].sum(1) / s[..., 0].sum(1))
def sur(t): return {l: crossing(np.log2(LV), np.stack([lk(t, l, x) for x in LV], 1), lk(t, "eng", 16))[0] - 4 for l in ("ukr",) + OTHER}
print("data", git("rev-parse", "--short", REF).strip())
M = {m: load(m) for m in ("base", "12.5M", "25M", "50M")}
for m, t in M.items():
    mono = all(all(u > v for u, v in zip(y, y[1:])) for l in ("eng", "ukr") + OTHER for y in [[t["flores", l, f"u{x}"][:, 1].sum() for x in LV]])
    same = all(np.array_equal(M["base"]["flores", l, "u16"][:, 0], t["flores", l, "u16"][:, 0]) for l in ("eng", "ukr") + OTHER)
    print(f"  {m}: KL falls with L in all languages {mono}; tokens equal to the base {same}")
S = {m: sur(t) for m, t in M.items()}
print("surcharge, base:", " ".join(f"{l} {S['base'][l][0]:+.3f}" for l in ("ukr",) + OTHER))
for m in ("12.5M", "25M", "50M"):
    f = {l: S["base"][l] - S[m][l] for l in ("ukr",) + OTHER}; o = np.mean([f[l] for l in OTHER], 0); d = f["ukr"] - o
    print(f"== {m}: did {q(d)} | UK fall {q(f['ukr'])} | others' mean fall {q(o)}")
    print("   falls:", " ".join(f"{l} {f[l][0]:+.3f}" for l in OTHER))
    if m == "50M": print("-> rule: did(50M) point", f"{d[0]:+.3f}", ">= 0.10: main runs" if d[0] >= .10 else "< 0.10: STOP")
