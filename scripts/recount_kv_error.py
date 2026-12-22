#!/usr/bin/env python3
"""Recount of critic's T1 (3fb8299): is the relative error of the cached K and V itself the same for all languages? NTREX, u16, raw window sums; 0.5 log2 of the ratio to English.
The critic's numbers were seen before this script. Usage: recount_kv_error.py [ref]"""
import csv, io, json, sys
import numpy as np
import recount_support as S, recount_d6 as R, predict_surcharge as Q
from recount_bits import git
ref = sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-22-bits"; E = {}
for repo, _, c, l, rows in S.colab():
    for r in rows:
        if c == "ntrex" and r["scheme"] == "u16": E.setdefault((S.norm(repo), l), []).append([float(r[k]) for k in ("ek_sum", "ev_sum", "n")])
done = {k[0] for k in E}
for d in S.DIRS:
    for f in git("ls-tree", "-r", "--name-only", ref, d).split():
        if not f.endswith("/windows.csv") or ".rot" in f: continue
        m = S.norm(json.loads(git("show", f"{ref}:{f[:-11]}meta.json"))["repo"])
        if m in done: continue
        for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{f}"))):
            if r["corpus"] == "ntrex" and r["variant"] == "a" and r["scheme"] == "u16": E.setdefault((m, r["lang"]), []).append([float(r[k]) for k in ("ek", "ev", "n")])
c = Q.cells(ref); G = list(S.LANGS); full = [m for m in sorted({r[1] for r in c}) if sum(r[1] == m for r in c) == 7]; F = {r[1]: r[0] for r in c}
B = R.nll(ref); C = {l: float(np.sum(v)) for l, v in json.loads(git("show", f"{ref}:results/2026-12-22_support/ids_meta.json"))["chars"]["ntrex"].items()}
z = lambda m, l, j: (lambda a: a[j] / a[2])(np.array(E[m, l]).sum(0)); print("bits", git("rev-parse", "--short", ref).strip()); R.NB = 1000; rng = np.random.default_rng(0)
for name, ms in (("unseen families (D6)", [m for m in full if F[m] not in R.SEEN]), ("all", full)):
    fam = [F[m] for m in ms]; X = np.array([[next(r[4] for r in c if r[1] == m and r[2] == l) for l in G] for m in ms]); T = np.array([[np.log(B[m, "ntrex", S.LANGS[l]][1] / C[S.LANGS[l]] / (B[m, "ntrex", "eng"][1] / C["eng"])) for l in G] for m in ms])
    for j, k in enumerate("KV"):
        D = np.array([[.5 * np.log2(z(m, S.LANGS[l], j) / z(m, "eng", j)) for l in G] for m in ms]); U = sorted(set(fam)); L = np.array([D[np.array(fam) == f].mean() for f in U]); q = np.percentile(L[rng.integers(0, len(U), (10000, len(U)))].mean(1), [2.5, 97.5]); r = R.fit(D, X, T, fam)["plain"]
        print(f"{name}, {len(ms)} models, {k}: level {L.mean():+.4f} [{q[0]:+.4f}, {q[1]:+.4f}]; largest |cell| {abs(D).max():.3f}; slope {r['coef']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]")
