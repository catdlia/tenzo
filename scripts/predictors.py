#!/usr/bin/env python3
"""DESCRIPTIVE, AFTER THE DATA (Falcon3 seen). (1) Which single predictor follows delta inside models. (2) The same for the same-text measure:
bits at which the summed KL of the same 32 parallel windows equals English at L=16; written before opening the branch's column delta_same_text.
NTREX, a positions, not adapted, seven languages, no Qwen2.5. Usage: predictors.py [ref]"""
import csv, io, json, sys
import numpy as np
import recount_support as S, recount_d6 as R, predict_surcharge as Q
from recount_bits import git, crossing
ref = sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-22-bits"; print("bits", git("rev-parse", "--short", ref).strip(), "colab", git("rev-parse", "--short", S.COLAB[0]).strip())
B = R.nll(ref); M = S.load(ref); one = np.ones((1, 32)); G = list(S.LANGS); C = {l: float(np.sum(v)) for l, v in json.loads(git("show", f"{ref}:results/2026-12-22_support/ids_meta.json"))["chars"]["ntrex"].items()}
c = Q.cells(ref); ms = [m for m in sorted({r[1] for r in c}) if sum(r[1] == m for r in c) == 7]; fam = np.array([next(r[0] for r in c if r[1] == m) for m in ms]); g = lambda k: np.array([[next(r[k] for r in c if r[1] == m and r[2] == l) for l in G] for m in ms])
D, X = g(3), g(4); n = lambda m, l: B[m, "ntrex", l][1]
T = np.array([[np.log(n(m, S.LANGS[l]) / n(m, "eng")) for l in G] for m in ms])  # ln tokens for the same text
Tc = np.array([[T[i, j] - np.log(C[S.LANGS[l]] / C["eng"]) for j, l in enumerate(G)] for i in range(len(ms))])  # ln tokens per character
def same(m, l):
    x = S.LANGS[l]; L = [k for k in (8, 11, 16, 23, 32, 64) if ("ntrex", x, k) in M[m]["T"]]; y = np.stack([S.lkl(M[m], "ntrex", x, k, one) for k in L], 1); t = S.lkl(M[m], "ntrex", "eng", 16, one) - np.log(n(m, x) / n(m, "eng"))
    b, _ = crossing(np.log2(L), y, t); d = float(b[0]) - 4; return d if np.isfinite(d) else (2. if y[0, -1] > t[0] else -1.)
E = np.array([[same(m, l) for l in G] for m in ms])
print("\nmodel: delta per element at equal loss per TOKEN / at equal loss on the SAME TEXT / 0.5 log2(token ratio)")
for i, m in enumerate(ms): print(f"  {m[:24]:24s} {'new ' if fam[i] not in R.SEEN else 'seen'}", " | ".join(f"{l} {D[i, j]:+.2f} {E[i, j]:+.2f} {T[i, j] / np.log(4):+.2f}" for j, l in enumerate(G)))
P = {"NLL/char": X, "NLL/token": X - Tc, "tokens/char": Tc}; new = np.array([f not in R.SEEN for f in fam]); fal = fam == "Falcon3"
wr = lambda Y, Z, k: float(np.corrcoef((Y[k] - Y[k].mean(1, keepdims=True)).ravel(), (Z[k] - Z[k].mean(1, keepdims=True)).ravel())[0, 1])
for name, Y in (("delta per token", D), ("delta same text", E)):
    print(f"\n{name}: r inside models"); print("  per model", " ".join(m[:12] + " " + "/".join(f"{np.corrcoef(Y[i], z[i])[0, 1]:+.2f}" for z in P.values()) for i, m in enumerate(ms)), "(" + "/".join(P) + ")")
    for s, k in (("new families", new), ("new without Falcon3", new & ~fal), ("Falcon3", fal), ("seen families", ~new), ("all", new | True)): print(f"  {s:20s}", " ".join(f"{p} {wr(Y, z, k):+.2f}" for p, z in P.items()))
U = sorted(set(fam))
def lofo(Y, cols, const):  # leave one family out, equal weight per family; mean absolute error
    out = []
    for f in U:
        def A(k): return np.column_stack([*[z[k].ravel() for z in cols], *([np.ones(k.sum() * 7)] if const else [])])
        a, b = fam != f, fam == f; w = np.sqrt(np.repeat([1 / (fam == q).sum() for q in fam[a]], 7)); q = np.linalg.lstsq(A(a) * w[:, None], Y[a].ravel() * w, rcond=None)[0]; out.append(np.abs(A(b) @ q - Y[b].ravel()).mean())
    return np.array(out)
print(f"\nleave one family out ({len(U)} families), mean absolute error in bits")
for name, Y in (("delta per token", D), ("delta same text", E)):
    for s, z, k in (("constant", [], 1), ("NLL/char", [X], 0), ("NLL/token + constant", [X - Tc], 1), ("tokens + constant", [T], 1), ("NLL/char, tokens/char", [X, Tc], 0)): v = lofo(Y, z, k); print(f"  {name}: {s:22s} {v.mean():.3f}  worst family {U[v.argmax()]} {v.max():.3f}")
v = np.array([np.abs(E - T / np.log(4))[fam == f].mean() for f in U]); print(f"  delta same text: pure arithmetic 0.5 log2(token ratio), nothing fitted {v.mean():.3f}")
F = np.array([[z[fam == f].mean() for z in (E, T / np.log(4), E - T / np.log(4))] for f in U]); ix = np.random.default_rng(0).integers(0, len(U), (10000, len(U)))
for k, s in enumerate(("same text", "token part", "rest")): print(f"  level over families: {s:11s} {F[:, k].mean():+.3f} [{np.percentile(F[:, k][ix].mean(1), 2.5):+.3f}, {np.percentile(F[:, k][ix].mean(1), 97.5):+.3f}]")
s = [E[i, X[i].argmax()] - E[i, X[i].argmin()] for i in np.flatnonzero(new)]; print("  span, new families: per token median", round(float(np.median([D[i, X[i].argmax()] - D[i, X[i].argmin()] for i in np.flatnonzero(new)])), 3), "same text", round(float(np.median(s)), 3), np.round(s, 2)); print("  same-text cells below zero:", int((E < 0).sum()), "of", E.size)
q = {(r["model"], r["lang"]): float(r["delta_same_text"]) for r in csv.DictReader(io.StringIO(git("show", f"{ref}:results/2026-12-22_support/delta.csv"))) if r["corpus"] == "ntrex"}
nm = {}
for d in S.DIRS:
    for f in git("ls-tree", "-r", "--name-only", ref, d).split():
        if f.endswith("/meta.json"): nm[S.norm(json.loads(git("show", f"{ref}:{f}"))["repo"])] = f.split("/")[-2].split(".legacy")[0].split(".fp")[0]
z = [(abs(E[i, j] - q[nm[m], S.LANGS[l]]), m, l) for i, m in enumerate(ms) for j, l in enumerate(G) if (nm.get(m), S.LANGS[l]) in q]; print(f"\ncheck against the branch's delta_same_text: {len(z)} cells, largest difference {max(z)}")
