#!/usr/bin/env python3
"""Recount of D-A5 (bits 3e445a1) from raw window sums; bits_gain.py was read only up to its docstring, its table was seen in the plan before this script.
KL per token = relative error of the last hidden state * KL per unit of it; each as 0.5 log2 of the ratio to English at the same L. Usage: recount_gain.py [ref]"""
import csv, io, json, sys
import numpy as np
import recount_support as S, recount_d6 as R, predict_surcharge as Q
from recount_bits import git
ref = sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-22-bits"; E = {}
for repo, _, c, l, rows in S.colab():
    for r in rows:
        if c == "ntrex": E.setdefault((S.norm(repo), l, r["scheme"]), []).append((float(r["kl_sum"]), float(r["dh_rel_sum"]), float(r["n"])))
done = {k[0] for k in E}
for d in S.DIRS:
    for f in git("ls-tree", "-r", "--name-only", ref, d).split():
        if not f.endswith("/windows.csv") or ".rot" in f: continue
        m = S.norm(json.loads(git("show", f"{ref}:{f[:-11]}meta.json"))["repo"])
        if m in done: continue
        for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{f}"))):
            if r["corpus"] == "ntrex" and r["variant"] == "a": E.setdefault((m, r["lang"], r["scheme"]), []).append((float(r["kl"]), float(r["dh"]), float(r["n"])))
c = Q.cells(ref); G = list(S.LANGS); full = [m for m in sorted({r[1] for r in c}) if sum(r[1] == m for r in c) == 7]; F = {r[1]: r[0] for r in c}; B = R.nll(ref); C = {l: float(np.sum(v)) for l, v in json.loads(git("show", f"{ref}:results/2026-12-22_support/ids_meta.json"))["chars"]["ntrex"].items()}
print("bits", git("rev-parse", "--short", ref).strip()); rng = np.random.default_rng(0)
for name, ms in (("unseen families (D6)", [m for m in full if F[m] not in R.SEEN]), ("all twelve", full)):
    fam = [F[m] for m in ms]; X = np.array([[next(r[4] for r in c if r[1] == m and r[2] == l) for l in G] for m in ms]); T = np.array([[np.log(B[m, "ntrex", S.LANGS[l]][1] / C[S.LANGS[l]] / (B[m, "ntrex", "eng"][1] / C["eng"])) for l in G] for m in ms])
    print(f"== {name}: {len(ms)} models")
    for u in ("u8", "u16", "u32"):
        z = lambda m, l: np.array(E[m, l, u]).sum(0); P = np.array([[(lambda a, b: (.5 * np.log2(a[0] / a[2] / (b[0] / b[2])), .5 * np.log2(a[1] / a[2] / (b[1] / b[2]))))(z(m, S.LANGS[l]), z(m, "eng")) for l in G] for m in ms]); assert all(len(E[m, S.LANGS[l], u]) == 32 for m in ms for l in G)
        for k, D in (("total", P[..., 0]), ("state error", P[..., 1]), ("KL per unit", P[..., 0] - P[..., 1])):
            U = sorted(set(fam)); L = np.array([D[np.array(fam) == f].mean() for f in U]); q = np.percentile(L[rng.integers(0, len(U), (10000, len(U)))].mean(1), [2.5, 97.5])
            t = f"  {u:3s} {k:12s} level {L.mean():+.3f} families [{q[0]:+.3f}, {q[1]:+.3f}]; UK {np.mean([D[np.array(fam) == f, G.index('UK')].mean() for f in U]):+.3f}"
            if u == "u16": R.NB = 1000; r = R.fit(D, X, T, fam); t += "; slope " + ", ".join(f"{n} {r[n]['coef']:+.2f} [{r[n]['lo']:+.2f}, {r[n]['hi']:+.2f}]" for n in ("plain", "language_constants"))
            print(t)
    if name[0] == "a": print("  per model, level of state error / KL per unit at u16:", " ".join(f"{m[:12]} {np.mean([.5 * np.log2((lambda a, b: a[1] / a[2] / (b[1] / b[2]))(np.array(E[m, S.LANGS[l], 'u16']).sum(0), np.array(E[m, 'eng', 'u16']).sum(0))) for l in G]):+.2f}" for m in ms))
