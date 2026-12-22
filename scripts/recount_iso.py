#!/usr/bin/env python3
"""Recount of the equal-noise control (bits aacef83, amendment D-A5, stage iso) from raw window sums. No cache error; noise of the same relative size on the last hidden state.
delta_iso = 0.5 log2(noise power English may have / noise power the language may have) at the same KL per token; target = English KL at the state error English gets from u16.
The table of the bits branch was seen before this script; bits_gain.py was not used. Usage: recount_iso.py [ref]"""
import csv, io, json, sys
import numpy as np
import recount_support as S, recount_d6 as R, predict_surcharge as Q
from recount_bits import git
ref = sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-22-bits"; D = "results/2026-12-22_support/iso/"; I = {}
for f in git("ls-tree", "-r", "--name-only", ref, D).split():
    if not f.endswith(".csv"): continue
    d = f.rsplit("/", 1)[0]; m = S.norm(json.loads(git("show", f"{ref}:{d}/meta.json"))["repo"])
    for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{f}"))): I.setdefault((m, r["lang"]), {}).setdefault(float(r["scheme"][3:]) if r["scheme"].startswith("iso") else 0., []).append((float(r["kl_sum"]), float(r["n"]), float(r["dh_rel_sum"])))
err = {}   # state error of English at u16
for repo, _, c, l, rows in S.colab():
    for r in rows:
        if c == "ntrex" and l == "eng" and r["scheme"] == "u16": err.setdefault(S.norm(repo), []).append((float(r["dh_rel_sum"]), float(r["n"])))
for d in S.DIRS:
    for f in git("ls-tree", "-r", "--name-only", ref, d).split():
        if f.endswith("/windows.csv") and ".rot" not in f:
            m = S.norm(json.loads(git("show", f"{ref}:{f[:-11]}meta.json"))["repo"])
            if (m, "eng") in I and m not in err: err[m] = [(float(r["dh"]), float(r["n"])) for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{f}"))) if r["corpus"] == "ntrex" and r["variant"] == "a" and r["lang"] == "eng" and r["scheme"] == "u16"]
c = Q.cells(ref); G = list(S.LANGS); ms = sorted({k[0] for k in I}); F = {r[1]: r[0] for r in c}; fam = [F[m] for m in ms]; assert len(ms) == 6 and all((m, l) in I for m in ms for l in ["eng", *S.LANGS.values()])
B = R.nll(ref); C = {l: float(np.sum(v)) for l, v in json.loads(git("show", f"{ref}:results/2026-12-22_support/ids_meta.json"))["chars"]["ntrex"].items()}
X = np.array([[next(r[4] for r in c if r[1] == m and r[2] == l) for l in G] for m in ms]); T = np.array([[np.log(B[m, "ntrex", S.LANGS[l]][1] / C[S.LANGS[l]] / (B[m, "ntrex", "eng"][1] / C["eng"])) for l in G] for m in ms]); tot = np.array([[next(r[3] for r in c if r[1] == m and r[2] == l) for l in G] for m in ms])
def curve(m, l, w=None):
    s = sorted(k for k in I[m, l] if k > 0); z = [np.array(I[m, l][k]).sum(0) for k in s]; assert all(len(I[m, l][k]) == 32 for k in s); return np.log2(s), np.log([a[0] / a[1] for a in z])
def inv(x, y, t):
    i = int(np.clip(np.searchsorted(y, t) - 1, 0, len(y) - 2)); return x[i] + (t - y[i]) * (x[i + 1] - x[i]) / (y[i + 1] - y[i])
iso = []
for m in ms:
    e = np.array(err[m]); e16 = np.log2(e[:, 0].sum() / e[:, 1].sum()); x, y = curve(m, "eng"); t = np.interp(e16, x, y); assert x[0] <= e16 <= x[-1] or print("noise outside the grid", m, 2 ** e16) is None; iso.append([.5 * (e16 - inv(*curve(m, S.LANGS[l]), t)) for l in G])
iso = np.array(iso); rng = np.random.default_rng(0); print("bits", git("rev-parse", "--short", ref).strip(), "models", *ms)
R.NB = 2000
for n, D in (("cache compression", tot), ("equal noise", iso), ("difference", tot - iso)):
    q = np.percentile(D[rng.integers(0, 6, (10000, 6))].mean((1, 2)), [2.5, 97.5]); r = R.fit(D, X, T, fam)
    print(f"{n:18s} level {D.mean():+.3f} families [{q[0]:+.3f}, {q[1]:+.3f}]; UK {D[:, G.index('UK')].mean():+.3f}; slope " + ", ".join(f"{k} {r[k]['coef']:+.2f} [{r[k]['lo']:+.2f}, {r[k]['hi']:+.2f}]" for k in ("plain", "language_constants")))
print("within-model correlation of the two over languages:", " ".join(f"{m[:12]} {np.corrcoef(tot[i], iso[i])[0, 1]:+.2f}" for i, m in enumerate(ms)))
for i, m in enumerate(ms): print(f"  {m[:22]:22s} cache", " ".join(f"{l} {v:+.2f}" for l, v in zip(G, tot[i])), "| noise", " ".join(f"{v:+.2f}" for v in iso[i]))
k = [i for i, l in enumerate(G) if l != "EL"]; print("same correlation without Greek:", " ".join(f"{m[:12]} {np.corrcoef(tot[i, k], iso[i, k])[0, 1]:+.2f}" for i, m in enumerate(ms)))
print("level per model, cache / noise:", " ".join(f"{m[:12]} {tot[i].mean():+.2f}/{iso[i].mean():+.2f}" for i, m in enumerate(ms)))
