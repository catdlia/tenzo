#!/usr/bin/env python3
"""Own recount of D-A18 (second base for the 9B pair) from the raw windows.csv of the cloud branch; bits_da18 code was not opened.
Rule (support PLAN.md, section 22, amended 25.12 13:15): for the taught language (UK in MamayLM-9B, BG in BgGPT-9B), each corpus, each base (pretrained gemma-2-9b, instruct gemma-2-9b-it):
  d = half log2(KL base / KL model) at u16, per token, no English anchor, no clipping; paired bootstrap over 32 windows, default_rng(0), 10000;
  cheaper if lower limit > 0, dearer if upper < 0, else not established; the worse corpus counts.
Beside: the same with the English anchor (crossing of KL per token of English at 16 levels), and the siblings at 9B on this card (section 15 measure).
    python3 scripts/recount_da18.py [git ref]"""
import csv, io, sys, numpy as np
from recount_bits import git, crossing
REF = sys.argv[1] if len(sys.argv) > 1 else "f00f0a09"; D = "results/2026-12-22_req/core_da18"; LV = (8, 11, 16, 23, 32, 64)
MS = ("gemma-2-9b", "gemma-2-9b-it", "mamaylm-9b", "bggpt-9b"); L = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell")
rng = np.random.default_rng(0); ix = np.vstack([np.arange(32), rng.integers(0, 32, (10000, 32))])
q = lambda v: f"{v[0]:+.3f} [{np.nanpercentile(v[1:], 2.5):+.3f}, {np.nanpercentile(v[1:], 97.5):+.3f}]"; lo = lambda v: np.nanpercentile(v[1:], 2.5); hi = lambda v: np.nanpercentile(v[1:], 97.5)
verd = lambda v: "cheaper" if lo(v) > 0 else "dearer" if hi(v) < 0 else "not established"
print("ref", git("rev-parse", "--short", REF).strip())
R = {}
for m in MS:
    A = {}
    for r in csv.DictReader(io.StringIO(git("show", f"{REF}:{D}/{m}/windows.csv"))): A.setdefault((r["corpus"], r["lang"], r["scheme"]), {})[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]), float(r["lp_fp_sum"]))
    R[m] = {k: np.array([v[i] for i in range(32)]) for k, v in A.items()}
for C in ("ntrex", "wmt24pp"):
    for l in ("eng", *L): assert all(np.array_equal(R[m][C, l, "fp"][:, 0], R[MS[0]][C, l, "fp"][:, 0]) for m in MS), ("tokens differ", C, l)
    k = lambda m, l, x=16: np.log(R[m][C, l, f"u{x}"][ix, 1].sum(1) / R[m][C, l, f"u{x}"][ix, 0].sum(1))
    X = {(m, l): crossing(np.log2(LV), np.stack([k(m, l, x) for x in LV], 1), k(m, "eng"))[0] - 4 for m in MS for l in L}
    print(f"== {C}")
    for mod, l in (("mamaylm-9b", "ukr"), ("bggpt-9b", "bul")):
        for b in ("gemma-2-9b", "gemma-2-9b-it"):
            d = (k(b, l) - k(mod, l)) / np.log(4); a = X[b, l] - X[mod, l]
            print(f"  {mod} {l} against {b}: {q(d)} -> {verd(d)} | with the English anchor {q(a)} -> {verd(a)}")
    nll = lambda m, l: -R[m][C, l, "fp"][:, 2].sum() / R[m][C, l, "fp"][:, 0].sum()
    print("  NLL per token:", {m: {l: float(round(nll(m, l), 3)) for l in ("eng", "ukr", "bul")} for m in MS})
    d = {l: X["bggpt-9b", l] - X["mamaylm-9b", l] for l in L}; uk, bg = d["ukr"], -d["bul"]; E = (uk + bg) / 2
    v = "not repeated" if hi(E) < .12 else "REPEATED" if min(lo(uk), lo(bg)) > 0 else "undetermined"
    print(f"  siblings 9B on this card: UK {q(uk)} | BG {q(bg)} | mean {q(E)} -> {v}")
