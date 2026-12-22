#!/usr/bin/env python3
"""Data of two figures: paper/data/fig_surcharge.csv (bits a language needs above English, token part and rest) and paper/data/fig_kl_bits.csv (KL against bits).
NTREX, 32 windows, all positions; not adapted models with all seven languages, no Qwen2.5. Equal weight per family. Reads committed branches; rerun when models are added.
Usage: surcharge_figure_data.py [ref]"""
import csv, sys
import numpy as np
import recount_support as S, recount_d6 as R, predict_surcharge as Q
from recount_bits import git, crossing, ROOT
ref = sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-22-bits"; src = f"bits {git('rev-parse', '--short', ref).strip()}, colab {git('rev-parse', '--short', S.COLAB[0]).strip()}"
B = R.nll(ref); M = S.load(ref); one = np.ones((1, 32)); G = ["EN", *S.LANGS]; code = {"EN": "eng", **S.LANGS}; LV = (8, 11, 16, 23, 32, 64)
c = Q.cells(ref); ms = [m for m in sorted({r[1] for r in c}) if sum(r[1] == m for r in c) == 7]; fam = np.array([M[m]["family"] for m in ms]); U = sorted(set(fam))
Y = np.array([[[float(S.lkl(M[m], "ntrex", code[l], L, one)[0]) if ("ntrex", code[l], L) in M[m]["T"] else np.nan for L in LV] for l in G] for m in ms])  # ln KL per token
T = np.array([[np.log(B[m, "ntrex", code[l]][1] / B[m, "ntrex", "eng"][1]) for l in G] for m in ms])  # ln tokens for the same text
def bits(i, j, add):
    k = ~np.isnan(Y[i, j]); b = float(crossing(np.log2(np.array(LV)[k]), (Y[i, j][k] + add)[None], Y[i, 0, 2:3])[0][0]); assert np.isfinite(b), (ms[i], G[j]); return b - 4
rng = np.random.default_rng(0); ix = rng.integers(0, len(U), (10000, len(U))); fm = lambda z: np.array([z[fam == f].mean(0) for f in U]); out = []
for j, l in enumerate(G[1:], 1):
    tot = np.array([bits(i, j, T[i, j]) for i in range(len(ms))]); tok = T[:, j] / np.log(4); per = np.array([bits(i, j, 0) for i in range(len(ms))]); rest = tot - tok
    for i, m in enumerate(ms): out.append(dict(kind="model", name=m, family=fam[i], lang=l, total=tot[i], tokens=tok[i], rest=rest[i], per_token=per[i], lo="", hi="", rest_lo="", rest_hi=""))
    q = {n: fm(z) for n, z in dict(total=tot, tokens=tok, rest=rest, per_token=per).items()}; ci = lambda n: np.percentile(q[n][ix].mean(1), [2.5, 97.5])
    out.append(dict(kind="mean", name=f"{len(ms)} models", family=f"{len(U)} families", lang=l, **{n: v.mean() for n, v in q.items()}, lo=ci("total")[0], hi=ci("total")[1], rest_lo=ci("rest")[0], rest_hi=ci("rest")[1]))
    r = out[-1]; print(l, " ".join(f"{k} {r[k]:+.3f}" for k in ("total", "lo", "hi", "tokens", "rest", "rest_lo", "rest_hi", "per_token")), "negative rest in", int((rest < 0).sum()), "of", len(ms))
f4 = lambda v: f"{v:.4f}" if isinstance(v, float) else v
def write(name, rows):
    with open(ROOT / "paper/data" / name, "w", newline="") as h: w = csv.DictWriter(h, [*rows[0], "source"], lineterminator="\n"); w.writeheader(); w.writerows({**{k: f4(float(v) if isinstance(v, np.floating) else v) for k, v in r.items()}, "source": src} for r in rows)
write("fig_surcharge.csv", out); K = []
for j, l in enumerate(G):
    for k, L in enumerate(LV):
        for kind, add in (("token", 0 * T[:, j]), ("text", T[:, j])):
            z = Y[:, j, k] - Y[:, 0, 2] + add; ok = ~np.isnan(z)
            if ok.all(): K.append(dict(measure=kind, lang=l, levels=L, bits=float(np.log2(L)), kl_ratio=float(np.exp(fm(z).mean()))))
write("fig_kl_bits.csv", K); print(src, len(ms), "models", len(U), "families;", len(K), "curve points"); print({(r["measure"], r["lang"], r["levels"]): round(r["kl_ratio"], 3) for r in K if r["lang"] in ("EN", "UK") })
