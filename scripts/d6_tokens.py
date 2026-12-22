#!/usr/bin/env python3
"""EXPLORATORY, written after Falcon3 was seen: what D6 looks like without the token term, and what the token term itself is.
Six unseen families, NTREX, L=16; family bootstrap 2000, seed 0. Reads commits given by the current branches. Usage: d6_tokens.py [ref]"""
import sys
import numpy as np
import recount_support as S, recount_d6 as R, predict_surcharge as Q, json
from recount_bits import git
ref = sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-22-bits"
print("bits", git("rev-parse", "--short", ref).strip(), "colab", git("rev-parse", "--short", S.COLAB[0]).strip())
B = R.nll(ref); C = {l: float(np.sum(v)) for l, v in json.loads(git("show", f"{ref}:results/2026-12-22_support/ids_meta.json"))["chars"]["ntrex"].items()}
c = [r for r in Q.cells(ref) if r[0] not in R.SEEN]; ms = [m for m in sorted({r[1] for r in c}) if sum(r[1] == m for r in c) == 7]; fam = [next(r[0] for r in c if r[1] == m) for m in ms]
G = list(S.LANGS); D = np.array([[next(r[3] for r in c if r[1] == m and r[2] == l) for l in G] for m in ms]); X = np.array([[next(r[4] for r in c if r[1] == m and r[2] == l) for l in G] for m in ms])
T = np.array([[np.log(B[m, "ntrex", S.LANGS[l]][1] / C[S.LANGS[l]] / (B[m, "ntrex", "eng"][1] / C["eng"])) for l in G] for m in ms])
print("model | per language: delta, ln NLL/char ratio, ln tokens/char ratio, ln NLL/token ratio")
for i, m in enumerate(ms): print(f"{m[:24]:24s}", " | ".join(f"{l} {D[i, j]:+.2f} {X[i, j]:+.2f} {T[i, j]:+.2f} {X[i, j] - T[i, j]:+.2f}" for j, l in enumerate(G)))
def ols(D, cols, lang):
    n, k = D.shape; r = np.arange(n * k); M = np.zeros((n * k, n + k * lang)); M[r, r // k] = 1
    if lang: M[r, n + r % k] = 1
    A = np.column_stack([*[x.ravel() for x in cols], M]); return np.linalg.lstsq(A, D.ravel(), rcond=None)[0][:len(cols)]
fam = np.array(fam); rng = np.random.default_rng(0); draws = [rng.integers(0, len(ms), len(ms)) for _ in range(2000)]; draws = [d for d in draws if len(set(d)) > 2]
assert len(set(fam)) == len(ms)
def show(name, cols, idx, lang):
    b = ols(D[idx], [x[idx] for x in cols], lang); v = np.array([ols(D[idx][q], [x[idx][q] for x in cols], lang) for q in (d for d in draws if d.max() < len(idx))]) if len(idx) == len(ms) else None
    print(f"  {name:34s} {'language constants' if lang else 'plain':18s}", " ".join(f"{b[k]:+.2f}" + (f" [{np.percentile(v[:, k], 2.5):+.2f}, {np.percentile(v[:, k], 97.5):+.2f}]" if v is not None else "") for k in range(len(cols))))
a = np.arange(len(ms)); nf = np.array([i for i in a if fam[i] != "Falcon3"])
for t, idx in (("all six families", a), ("without Falcon3", nf)):
    print(t)
    for lang in (0, 1):
        show("NLL/char, tokens/char (rule D6)", [X, T], idx, lang); show("NLL/char alone", [X], idx, lang); show("tokens/char alone", [T], idx, lang); show("NLL/token alone", [X - T], idx, lang)
