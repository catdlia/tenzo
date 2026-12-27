#!/usr/bin/env python3
"""Own recount of D-A10 (PLAN_DA10.md of agy): the real q4_0 KV cache of llama.cpp, with and without the Hadamard rotation, against the cache simulator (L=16), six models of D-A7, NTREX.
bits_da10.py was not opened. delta_kv = clip(1/2 log2(KL_lang / KL_EN), -1, 2), KL per token over windows; r = Pearson over seven languages within a model, mean over families;
bootstrap 10000, families then windows. Refuted: upper limit < 0.5 (first). Confirmed: lower limit > 0.5, rank correlation > 0 in >= 5 of 6, r on different windows > 0.5. Else undetermined.
Beside: equal-noise control (iso/, delta_iso = bits language X needs to reach the English KL of the cache at L=16 under equal relative noise, levels one bit apart) and engine minus control.
    python3 scripts/recount_da10.py [git ref] > results/paper/recount_da10.txt"""
import csv, io, json, sys
import numpy as np
import recount_support as S
from recount_bits import git, crossing
a = [x for x in sys.argv[1:] if not x.startswith("--")]; ref = a[0] if a else "7f46b64b"; D = "results/2026-12-22_support/da10/kv"; I = "results/2026-12-22_support/iso"
K = list(S.LANGS.values()); G = list(S.LANGS); AL = ["eng", *K]; SCH = ("q4_0", "q4_0_norot", "q5_0", "q8_0"); ISO = (0.0004, 0.0016, 0.0064, 0.0256, 0.1024)
X = {}
for d in sorted({f.rsplit("/", 1)[0] for f in git("ls-tree", "-r", "--name-only", ref, D).split() if f.endswith(".csv")}):
    n = d.rsplit("/", 1)[1]; m = json.loads(git("show", f"{ref}:{d}/meta.json")); repo = S.norm(m.get("repo") or m["model"]); A = {}
    for l in AL:
        for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{d}/ntrexkv_{l}.csv"))):
            if r["scheme"] in SCH: A.setdefault((l, r["scheme"]), np.full((32, 2), np.nan))[int(r["window"])] = float(r["n"]), float(r["kl_sum"])
    assert all(np.isfinite(A[l, s]).all() for l in AL for s in SCH), n
    iso = {}
    for l in AL:
        for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{I}/{n[:-5]}.{'fp32' if n.startswith('tinyllama') else 'legacy32'}/ntrexiso_{l}.csv"))): iso.setdefault((l, float(r["scheme"][3:])), np.full((32, 2), np.nan))[int(r["window"])] = float(r["n"]), float(r["kl_sum"])
    assert all(np.isfinite(iso[l, v]).all() for l in AL for v in ISO), n
    X[repo] = (n[:-5], A, iso)
M = S.load(ref); ms = sorted(X); assert all(m in M for m in ms), [m for m in ms if m not in M]; fam = [M[m]["family"] for m in ms]; F = sorted(set(fam)); nm = len(ms)
print("ref", git("rev-parse", "--short", ref).strip(), nm, "models:", ", ".join(f"{X[m][0]} ({f})" for m, f in zip(ms, fam)))
for m in ms:
    A = X[m][1]; print(f"  gate {X[m][0]}: KL q8_0 < q5_0 < q4_0 per token in all languages:", all((A[l, 'q8_0'][:, 1].sum() < A[l, 'q5_0'][:, 1].sum() < A[l, 'q4_0'][:, 1].sum()) for l in AL))
one = np.ones((1, 32)); rng = np.random.default_rng(0); N = 10000; W = np.vstack([np.bincount(i, minlength=32) for i in rng.integers(0, 32, (N, 32))]).astype(float)
pf = rng.integers(0, len(F), (len(F), N)); q = lambda v: np.percentile(v, [2.5, 97.5])
kl = lambda t, w: (w @ t[:, 1]) / (w @ t[:, 0])
dk = lambda m, s, w: np.stack([np.clip(.5 * np.log2(kl(X[m][1][k, s], w) / kl(X[m][1]["eng", s], w)), -1, 2) for k in K], 1)
dc = lambda m, w: np.stack([S.bits(M[m], "ntrex", k, w) for k in K], 1)
xb = -.5 * np.log2(ISO)[::-1]  # bits axis, ascending; noise levels one bit apart
def di(m, w):
    tgt = S.lkl(M[m], "ntrex", "eng", 16, w); y = lambda l: np.stack([np.log(kl(X[m][2][l, v], w)) for v in ISO[::-1]], 1)
    be = crossing(xb, y("eng"), tgt)[0]; return np.stack([np.clip(crossing(xb, y(k), tgt)[0] - be, -1, 2) for k in K], 1)
c_ = lambda a: a - a.mean(-1, keepdims=True); cor = lambda a, b: (c_(a) * c_(b)).sum(-1) / np.sqrt((c_(a) ** 2).sum(-1) * (c_(b) ** 2).sum(-1)); rank = lambda v: v.argsort(-1).argsort(-1).astype(float)
famean = lambda rb: np.take_along_axis(np.stack([rb[[i for i, f in enumerate(fam) if f == u]].mean(0) for u in F]), pf, 0).mean(0)
point = lambda r: np.mean([r[[i for i, f in enumerate(fam) if f == u]].mean() for u in F])
ev = (np.arange(32) % 2 == 0)[None].astype(float); od = 1 - ev; c1 = np.array([dc(m, one)[0] for m in ms]); cW = {m: dc(m, W) for m in ms}
iso1 = np.array([di(m, one)[0] for m in ms]); isoB = np.stack([cor(di(m, W), cW[m]) for m in ms]); ri = cor(iso1, c1)
print(f"equal-noise control r(iso, cache) {point(ri):+.3f} [{q(famean(isoB))[0]:+.3f}, {q(famean(isoB))[1]:+.3f}] | by model", " ".join(f"{X[m][0]} {x:+.2f}" for m, x in zip(ms, ri)))
out = {}
for s in SCH:
    g = np.array([dk(m, s, one)[0] for m in ms]); r = cor(g, c1); rb = np.stack([cor(dk(m, s, W), cW[m]) for m in ms]); boot = famean(rb); lo, hi = q(boot); p = point(r)
    rho = cor(rank(g), rank(c1)); two = np.array([(cor(dk(m, s, ev), dc(m, od))[0] + cor(dk(m, s, od), dc(m, ev))[0]) / 2 for m in ms])
    v = "REFUTED" if hi < .5 else "CONFIRMED" if lo > .5 and (rho > 0).sum() >= 5 and two.mean() > .5 else "undetermined"; out[s] = g
    tag = f" -> RULE: {v}" if s in ("q4_0", "q4_0_norot") else " (description)"
    print(f"== {s}: r(engine, cache) {p:+.3f} [{lo:+.3f}, {hi:+.3f}] | by model", " ".join(f"{X[m][0]} {x:+.2f}" for m, x in zip(ms, r)))
    print(f"   Spearman > 0 in {(rho > 0).sum()} of {nm} (" + " ".join(f"{x:+.2f}" for x in rho) + f"); different windows {two.mean():+.3f}" + tag)
    d = boot - famean(isoB); print(f"   engine minus equal-noise control {p - point(ri):+.3f} [{q(d)[0]:+.3f}, {q(d)[1]:+.3f}]")
print("r(q4_0, q4_0_norot) by model:", " ".join(f"{X[m][0]} {x:+.2f}" for m, x in zip(ms, cor(out['q4_0'], out['q4_0_norot']))))
for m, a_, b_ in zip(ms, out["q4_0"], c1): print(f"  {X[m][0]:16s} q4_0", " ".join(f"{l} {x:+.2f}" for l, x in zip(G, a_)), "| cache", " ".join(f"{l} {x:+.2f}" for l, x in zip(G, b_)))
