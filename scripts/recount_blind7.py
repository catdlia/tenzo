#!/usr/bin/env python3
"""Recount of two answers to blind round 7, own code. Description, after the data. The script of the critic was read, not reused.
1. Siblings on Mistral-7B without the English reference: half log2 KL per token at 16 levels, LeoLM minus Bielik; split of the effect under three references.
2. r of table 2 (Pearson over seven languages inside a model, mean of six models) on windows free of no-break spaces in Polish and Czech.
    python3 scripts/recount_blind7.py > results/paper/recount_blind7.txt"""
import csv, io, itertools, numpy as np
import sibling_table as T
from sibling_table import cache, weights, sur, B, G
from recount_bits import git
q = lambda v: f"{v[0]:+.3f} [{np.nanpercentile(v[1:], 2.5):+.3f}, {np.nanpercentile(v[1:], 97.5):+.3f}]"
raw = lambda t: {l: np.log(t[l, 16][T.ix, 1].sum(1) / t[l, 16][T.ix, 0].sum(1)) / np.log(4) for l in T.CODE if (l, 16) in t and np.isfinite(t[l, 16]).all()}
C7, W7 = (B, f"{T.S}/data"), (G, "results/2026-12-23_big/wq_7b")
for name, load in (("cache ntrex", lambda m: cache(C7, m, "ntrex")), ("cache wmt24pp", lambda m: cache(C7, m, "wmt24pp")), ("weights ntrex", lambda m: weights(W7, m))):
    t = {m: load(m) for m in ("mistral-7b", "bielik-7b", "leolm-7b")}; m0, a, b = (raw(t[m]) for m in t); d = {l: b[l] - a[l] for l in a if l in b}; U = [l for l in d if l not in ("pol", "deu", "eng")]
    print(f"== 7B {name}, LeoLM minus Bielik, no reference:", " ".join(f"{T.CODE[l]} {q(v)}" for l, v in d.items()))
    e = (d["pol"] - d["deu"]) / 2; s = np.mean([d[l] for l in U], 0); con = {(x, y): abs(d[x] - d[y]) / 2 for x, y in itertools.combinations(["eng", *U], 2)}; k = max(con, key=lambda c: con[c][0]); top = np.max(list(con.values()), 0)
    x, y = sur(t["bielik-7b"]), sur(t["leolm-7b"])
    print(f"   split Polish / German: against English {q(y['pol'] - x['pol'])} / {q(x['deu'] - y['deu'])}; no reference {q(d['pol'])} / {q(-d['deu'])}; against {len(U)} untaught {q(d['pol'] - s)} / {q(s - d['deu'])}")
    print(f"   effect, no reference {q(e)}; largest contrast of untaught languages, English included {k} {q(top)}; effect minus it {q(e - top)}")
    for z, n in ((a, "Bielik"), (b, "LeoLM")): print(f"   {n} against Mistral-7B:", " ".join(f"{T.CODE[l]} {z[l][0] - m0[l][0]:+.2f}" for l in z if l in m0), "| mean of untaught", q(np.mean([z[l] - m0[l] for l in U if l in m0], 0)))

import json, recount_support as S
G_, K = list(S.LANGS), list(S.LANGS.values()); D, D0, CO = "results/2026-12-22_support/gguf", "results/2026-12-22_req/core_3", "origin/claude/2026-12-19-colab"; Q4, WT = {}, {}
for src, root, out in ((B, D, Q4), (CO, D0, WT)):
    for d in sorted({f.rsplit("/", 1)[0] for f in git("ls-tree", "-r", "--name-only", src, root).split() if f.endswith(".csv")}):
        if "failed" in d or (src == B and not d.endswith(".cuda")): continue
        meta = json.loads(git("show", f"{src}:{d}/meta.json")); m = S.norm(meta.get("repo") or meta["model"])
        for f in git("ls-tree", "--name-only", src, d + "/").split():
            if f.endswith(".csv"):
                for i, r in enumerate(csv.DictReader(io.StringIO(git("show", f"{src}:{f}")))):
                    l = r.get("lang") or f.rsplit("_", 1)[1][:-4]; s = r["scheme"]
                    k = (l, s) if src == B else ("ntrex", l, int(s[1:])) if s[0] == "w" and s[1:].isdigit() else None
                    if k and (src != B or s == "Q4_K_M"): T.add(out.setdefault(m, dict(T={}))["T"], k, r, "kl_sum")
M = S.load(B); ms = sorted(Q4); assert ms == sorted(WT) and len(ms) == 6
half = lambda m, W: np.stack([np.clip(.5 * np.log2(((W @ Q4[m]["T"][l, "Q4_K_M"][:, 1]) / (W @ Q4[m]["T"][l, "Q4_K_M"][:, 0])) / ((W @ Q4[m]["T"]["eng", "Q4_K_M"][:, 1]) / (W @ Q4[m]["T"]["eng", "Q4_K_M"][:, 0]))), -1, 2) for l in K], 1)
bits = lambda X, m, W: np.stack([S.bits(X[m], "ntrex", l, W) for l in K], 1); rng = np.random.default_rng(7); NB = 4000
def pearson(a, b): a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True); return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
print("\n== r of table 2, Pearson inside a model over languages, mean of six models; bootstrap over models and windows")
keep = [i for i, l in enumerate(G_) if l not in ("PL", "CS")]
for name, ix in (("all 32 windows", range(32)), ("windows 0-22, spaces in both", range(23)), ("windows 26-31, no spaces in Polish or Czech", range(26, 32))):
    ix = np.array(list(ix)); W = np.zeros((NB + 1, 32)); W[0, ix] = 1
    for b in range(1, NB + 1): np.add.at(W[b], rng.choice(ix, len(ix)), 1)
    c, g, w = (np.stack([f(m, W) for m in ms]) for f in (lambda m, W: bits(M, m, W), half, lambda m, W: bits(WT, m, W))); pick = rng.integers(0, 6, (6, NB))
    for lab, cols in (("seven languages", list(range(7))), ("without Polish and Czech", keep)):
        out = []
        for x in (g, w): r = pearson(x[..., cols], c[..., cols]); out.append(q(np.r_[r[:, 0].mean(), np.take_along_axis(r[:, 1:], pick, 0).mean(0)]))
        print(f"  {name}, {lab}: Q4_K_M {out[0]} | our grid {out[1]}")
