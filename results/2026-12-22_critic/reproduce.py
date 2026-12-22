#!/usr/bin/env python3
"""C5. One command: python results/2026-12-22_critic/reproduce.py  -> numbers.csv, printed list of what does not reproduce.
Every number of outline_D.md and THESES_D.md (654efb2) from committed window sums with the critic's own code (code/crit.py, code/variants.py); no code of the authors is used."""
import csv, json, os, pathlib, sys
os.environ.setdefault("OMP_NUM_THREADS", "2")
H = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(H / "code"))
import numpy as np
import crit as K, variants as V
NB = 5000
T, C, W = V.table(), K.draws(NB), K.windows(); out = []
def put(where, what, said, got, tol):
    said, got = np.atleast_1d(said).astype(float), np.atleast_1d(got).astype(float)
    ok = abs(got[0] - said[0]) <= tol[0] + 1e-9 and all(abs(g - s) <= tol[1] + 1e-9 for g, s in zip(got[1:], said[1:])) and all((g > 0) == (s > 0) or s == 0 for g, s in zip(got[1:], said[1:]))
    out.append([where, what, " ".join(f"{x:g}" for x in said), " ".join(f"{x:.4f}" for x in got), "yes" if ok else "NO"])
P, L, X = (.0051, .02), (.0051, .03), (.0051, 0)
ix = K.LANGS.index
D6, _ = V.delta(T, K.NEW, C); N6, _ = V.delta(T, K.NEW, C, noise=True); nll, tok = V.preds(T, K.NEW)
s = lambda D, x, lg=False, ms=K.NEW: K.slope(D, x, ms, lg)[0][0]
put("THESES", "D6 slope", [.69, .46, .89], s(D6, [nll, tok]), P); put("THESES", "D6 slope, language constants", [.88, .46, 1.07], s(D6, [nll, tok], True), P)
put("THESES", "D6 without tokens", [.33, -.01, .55], s(D6, [nll]), P); put("THESES", "D6 minus delta_noise", [.37], s(N6, [nll, tok])[:1], X); put("THESES", "D6 minus delta_noise, language constants", [.42], s(N6, [nll, tok], True)[:1], X)
old3 = ("granite-3.3-2b", "phi-4-mini", "salamandra-2b"); i3 = [K.NEW.index(m) for m in old3]; q = D6[i3], (D6 - N6)[i3], N6[i3]; x3 = [nll[i3], tok[i3]]
for nm, x, said in (("tokens in", x3, (.70, .39, .32)), ("tokens out", x3[:1], (.52, .14, .38))):
    for d, v, k in zip(q, said, ("delta", "delta_noise", "rest")): put("THESES", f"slope, 3 old families, {nm}, {k}", [v], s(d, x, ms=old3)[:1], X)
four = (*old3, "llama-3.2-1b"); A, _ = V.delta(T, four, C); B, _ = V.delta(T, four, C, noise=True)
for v, k, said in ((A, "delta", [.35, .17, .48]), (A - B, "delta_noise", [-.05, -.09, -.02]), (B, "rest", [.40, .20, .57])): put("THESES", f"level, 4 families, {k}", said, K.fam_boot(v.mean(1), four), L)
put("THESES", "delta_noise below zero, cells of 28", 23, ((A - B)[..., 0] < 0).sum(), X)
t = V.rule_text(T, C)
put("THESES", "same text, 11 families", [.68, .55, .79], t["text_total"][:3], P); put("THESES", "same text, cells below zero of 84", 0, int(t["text_total"][4].split("=")[-1].split("/")[0]), X)
put("THESES", "of it tokens", [.47], t["text_total"][0] - t["text_rest"][0], X); put("THESES", "labelled 'per token (delta)': +0.21", [.21], t["level_per_token"][0], X); put("THESES", "+0.21 as same text minus token arithmetic", [.21], t["text_rest"][0], X)
f = D6[K.NEW.index("falcon3-3b"), :, 0]
for l, v in (("ukr", -.12), ("bul", -.16), ("ell", -.20)): put("OBJECTIONS", f"Falcon3 {l}", v, f[ix(l)], X)
r = V.rule_d2(T, C); put("THESES", "D2 drop, 2 pairs", [.12, -.08, .34], r["D2_drop"][:3], P)
sm = V.delta(T, ["smollm3-3b"], C)[0][0]; put("outline", "SmolLM3 UK", .52, sm[ix("ukr"), 0], X); put("outline", "SmolLM3 DE", -.07, sm[ix("deu"), 0], X)
# memory factors: any composition; the text says "median of 10 models"
all13 = [m for m in K.FAM if ("a", "ukr", "", "u16") in T[m]]; ten = [m for m in all13 if m not in ("falcon3-3b", "gemma-2-2b-it", "tinyllama-1.1b")]
for ms, nm in ((ten, "10 models"), (all13, f"{len(all13)} models measured now")):
    d = V.delta(T, ms, C[:1], langs=("ukr",))[0][:, 0, 0]; tk = np.array([T[m]["a", "ukr", "", "u16"]["n"].sum() / T[m]["a", "eng", "", "u16"]["n"].sum() for m in ms])
    put("outline", f"UK bits factor, median, {nm}", 1.06, np.median(1 + d / 4), X); put("outline", f"UK tokens factor, median, {nm}", 1.76, np.median(tk), X); put("OBJECTIONS", f"UK together, median, {nm}", 1.94, np.median((1 + d / 4) * tk), X)
# B1 pool: three rotations where all exist, 6 models
import glob
pool = ("olmo-2-1b", "eurollm-1.7b", "qwen3-1.7b", "llama-3.2-3b", "smollm3-3b", "gemma-3-4b-pt")
def rot(m, l):
    S = {}
    for p in sorted(glob.glob(str(K.BITS / f"data/{m}.*/windows.csv"))):
        for z in csv.DictReader(open(p)):
            if (z["corpus"], z["variant"], z["lang"]) == ("ntrex", "a", l) and z["scheme"] in {f"u{x}" for x in K.GRID}: S.setdefault(p, {}).setdefault(int(z["scheme"][1:]), np.zeros((2, 32)))[:, int(z["window"])] = float(z["n"]), float(z["kl"])
    return list(S.values())
U = []
for m in pool:
    e, u = rot(m, "eng"), rot(m, "ukr"); lv = sorted(set.intersection(*map(set, e + u))); c = lambda S, x: (C @ sum(z[x][1] for z in S)) / (C @ sum(z[x][0] for z in S))
    U.append(np.clip(K.crossing(np.log2(lv), np.log(np.stack([c(u, x) for x in lv], -1)), np.log(c(e, 16)))[0] - 4, -1, 2))
U = np.stack(U); put("outline", "B1 UK pool, 6 models", .20, K.fam_boot(U, pool)[0], X); k = [i for i, m in enumerate(pool) if m != "smollm3-3b"]; put("outline", "B1 UK pool without SmolLM3", .13, U[k, 0].mean(), X)
with open(H / "numbers.csv", "w", newline="") as fo: w = csv.writer(fo); w.writerow("document number printed recomputed match".split()); w.writerows(out)
V.main(1000) if "--variants" in sys.argv else None
print(sum(o[-1] == "yes" for o in out), "of", len(out), "match"); [print("NO ", *o[:4], sep=" | ") for o in out if o[-1] == "NO"]
