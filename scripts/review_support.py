#!/usr/bin/env python3
"""Checks for the review of D1-D5, made before any new delta. Run from the repository root.
A) is "declared" the same variable as tokens per character or base NLL? committed FLORES-32 scores only.
B) simulation: how often does D1 say "confirmed" if only the language matters and the card does not."""
import sys, csv, json, subprocess as sp
sys.path.insert(0, "scripts")
import numpy as np
import explore_lang8 as X
L = ["de", "cs", "pl", "bg", "uk", "tr", "el"]
sup = {r["model"]: r for r in csv.DictReader(open("results/paper/LANG_SUPPORT.csv"))}
ch = json.loads(sp.run(["git", "show", "origin/claude/2026-12-22-bits:results/2026-12-22_support/ids_meta.json"], capture_output=True, text=True, check=True).stdout)["chars"]
key = next(k for k in ch if "flores" in k.lower()) if any("flores" in k.lower() for k in ch) else None
C = ch[key] if key else ch
tot = lambda l: float(np.sum(C[X.L3[l]]))
name = {"apertus-8b": "Apertus-8B", "falcon3-7b": "Falcon3-7B", "granite-3.3-8b": "Granite-3.3-8B", "salamandra-7b": "Salamandra-7B", "smollm3-3b": "SmolLM3-3B", "llama-3.2-3b": "Llama-3.2-3B"}
rows = []
for m, s in X.MODELS:
    if m not in name: continue
    g = {l: [np.array(x.split()[1:], float) for x in X.sp.run(["git", "show", X.path(m, s, "f16_f16", l)], capture_output=True, text=True, check=True).stdout.splitlines() if x.startswith("lp")] for l in ["en"] + L}
    q = {l: [np.array(x.split()[1:], float) for x in X.sp.run(["git", "show", X.path(m, s, "q4_0_q4_0", l)], capture_output=True, text=True, check=True).stdout.splitlines() if x.startswith("lp")] for l in ["en"] + L}
    n = {l: sum(map(len, g[l])) for l in g}; b = {l: -sum(x.sum() for x in g[l]) for l in g}; d = {l: (b[l] * 0 - sum(x.sum() for x in q[l]) - b[l]) / n[l] for l in g}
    for l in L:
        rows.append((name[m], l, int(sup[name[m]][l.upper()] == "1"), np.log(n[l] / tot(l) / (n["en"] / tot("en"))), np.log(b[l] / tot(l) / (b["en"] / tot("en"))), b[l] / n[l] / (b["en"] / n["en"]), d[l] * 1000))
print("model language declared ln(tokens/char vs EN) ln(NLL/char vs EN) NLL/token vs EN, extra loss per token at q4_0/q4_0 (1e-3 nats)")
for r in rows: print("%-15s %s %d %+.2f %+.2f %.2f %+.1f" % r)
use = [r for r in rows if sup[r[0]]["usable_D1"] == "1"]; mods = sorted({r[0] for r in use})
dm = lambda v: np.concatenate([np.array([x for x, r in zip(v, use) if r[0] == m]) - np.mean([x for x, r in zip(v, use) if r[0] == m]) for m in mods])
order = np.concatenate([[i for i, r in enumerate(use) if r[0] == m] for m in mods])
A = [dm([r[k] for r in use]) for k in (2, 3, 4, 6)]
print("\nA) within model, D1 models with scores:", mods)
for a, b, t in ((0, 1, "declared ~ ln tokens/char"), (0, 2, "declared ~ ln NLL/char"), (1, 2, "ln tokens/char ~ ln NLL/char")):
    r = np.corrcoef(A[a], A[b])[0, 1]; print("  r(%s) = %+.2f, VIF %.1f" % (t, r, 1 / (1 - r * r)))
for m in mods: x = [(r[2], r[3], r[4]) for r in use if r[0] == m]; print("  ", m, "mean ln tokens/char declared %+.2f, not %+.2f; ln NLL/char %+.2f, %+.2f" % tuple(np.mean([z[k] for z in x if z[0] == d]) for k in (1, 2) for d in (1, 0)))

print("\nB) simulation: delta = language effect + model effect + noise; the card has NO effect")
D1 = [k for k in sup if sup[k]["usable_D1"] == "1"]
first = ["Granite-3.3-2B", "SmolLM3-3B", "Llama-3.2-1B", "Llama-3.2-3B", "Phi-4-mini", "Salamandra-2B"]
allc = [k for k in sup if all(sup[k][l.upper()] in "01" for l in L)]
Y = lambda ms: np.array([[int(sup[m][l.upper()]) for l in L] for m in ms])
rng = np.random.default_rng(0)
base = np.array([0.0, .5, .5, .75, .7, .6, 1.0])  # order of difficulty for all models, German easiest, Greek hardest; an assumption
def stat(D, Z, fam):
    s = np.array([D[i][Z[i] == 0].mean() - D[i][Z[i] == 1].mean() for i in range(len(D))]); return np.array([s[fam == f].mean() for f in np.unique(fam)])
def coef(D, Z):  # declared in delta ~ model + language + declared
    n, k = Z.shape; M = np.zeros((n * k, n + k)); y = D.ravel(); z = Z.ravel().astype(float)
    M[np.arange(n * k), np.repeat(np.arange(n), k)] = 1; M[np.arange(n * k), n + np.tile(np.arange(k), n)] = 1
    P = lambda v: v - M @ np.linalg.lstsq(M, v, rcond=None)[0]
    zr, yr = P(z), P(y); return (zr @ yr) / (zr @ zr)
def run(ms, scale, eff, sims=300, np_=2000, nb=1000):
    Z = Y(ms); fam = np.array([sup[m]["family"] for m in ms]); conf = p01 = lb = 0; co = []
    for _ in range(sims):
        D = base * scale * rng.lognormal(0, .3, (len(ms), 1)) - eff * Z + rng.normal(0, .06, Z.shape); f = stat(D, Z, fam); t = f.mean()
        lo = np.percentile(f[rng.integers(0, len(f), (nb, len(f)))].mean(1), 2.5)
        null = np.zeros((np_, len(ms)))
        for i in range(len(ms)):
            q = np.argsort(rng.random((np_, 7)), 1); zz = Z[i][q]; null[:, i] = (D[i] * (1 - zz)).sum(1) / (1 - zz).sum(1) - (D[i] * zz).sum(1) / zz.sum(1)
        nt = np.stack([null[:, fam == f_].mean(1) for f_ in np.unique(fam)], 1).mean(1); p = (1 + (nt >= t).sum()) / (1 + np_)
        conf += lo > 0 and p < .01; p01 += p < .01; lb += lo > 0; co.append(coef(D, Z))
    return conf / sims, p01 / sims, lb / sims, np.mean(co), np.std(co)
for ms, t in ((first, "first queue, 6 models"), (D1, "all 11 usable models")):
    for scale in (0, .1, .2, .3):
        for eff in (0, .15):
            c, p, l, m, sd = run(ms, scale, eff); print("  %-24s spread DE..EL %.1f bit, true card effect %.2f: confirmed %.0f %% (p<0.01 %.0f, bound>0 %.0f); adjusted coefficient %+.3f sd %.3f" % (t, scale, eff, 100 * c, 100 * p, 100 * l, m, sd))
Zf, Za = Y(first), Y(D1); ext = D1 + [m for m in allc if m not in D1]
for ms, t in ((first, "first"), (D1, "D1 models"), (ext, "D1 + models with all or none declared")):
    Z = Y(ms); s = np.std([coef(rng.normal(0, .06, Z.shape), Z) for _ in range(500)]); print("  adjusted coefficient, noise sd 0.06, %-38s n=%2d: sd %.3f" % (t, len(ms), s))
print("  languages: declared in / not declared in", {l: (int(Za[:, i].sum()), int((1 - Za[:, i]).sum())) for i, l in enumerate(L)}, "first queue", {l: (int(Zf[:, i].sum()), int((1 - Zf[:, i]).sum())) for i, l in enumerate(L)})
