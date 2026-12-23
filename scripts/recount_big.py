#!/usr/bin/env python3
"""Own recount of V1, V2, V3 (level), V5 and the 12B adaptation pairs of the big study, from windows.csv and tokens_summary.csv. big_analyze.py and big_recount.py were not opened.
delta = bits above 4 that a language needs for the KL of English at 16 levels, per token and for the same text."""
import csv, io, json, sys, numpy as np
from recount_bits import git, crossing
import recount_d6 as R
R.NB = 2000; REF = sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-23-big"; D = "results/2026-12-23_big"; L = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell"); LV = (8, 11, 16, 23, 32, 64); rng = np.random.default_rng(0); T5 = {4: 3.182, 6: 2.571}
C = {l: float(np.sum(v)) for l, v in json.loads(git("show", "origin/claude/2026-12-22-bits:results/2026-12-22_support/ids_meta.json"))["chars"]["ntrex"].items()}
def model(d, drop=None):
    W = {}; B = {}
    for r in csv.DictReader(io.StringIO(git("show", f"{REF}:{D}/{d}/windows.csv"))):
        if r["corpus"] == "ntrex" and r["variant"] == "a" and not r["partner"] and r["scheme"][0] == "u": W.setdefault((r["lang"], r["scheme"]), {})[int(r["window"])] = (float(r["n"]), float(r["kl"]))
    for r in csv.DictReader(io.StringIO(git("show", f"{REF}:{D}/{d}/tokens_summary.csv"))):
        if r["corpus"] == "ntrex" and r["scheme"] == "u16": B[r["lang"]] = (float(r["nll_fp"]), float(r["n"]))
    A = {k: np.array([v[i] for i in range(32)]) for k, v in W.items()}; lv = [x for x in LV if ("eng", f"u{x}") in A]; keep = np.array([i for i in range(32) if i != drop]); ix = np.vstack([keep, keep[rng.integers(0, len(keep), (2000, len(keep)))]]); o = {}
    for text in (0, 1):
        f = lambda l, x: np.log(A[l, f"u{x}"][ix, 1].sum(1) / (1 if text else A[l, f"u{x}"][ix, 0].sum(1))); e = f("eng", 16)
        o[text] = np.array([crossing(np.log2(lv), np.stack([f(l, x) for x in lv], 1), e)[0] - 4 for l in L])   # 7 x (1 + repeats)
    o["X"] = np.array([np.log(B[l][0] * B[l][1] / C[l] / (B["eng"][0] * B["eng"][1] / C["eng"])) for l in L]); o["T"] = np.array([np.log(B[l][1] / C[l] / (B["eng"][1] / C["eng"])) for l in L]); o["KL"] = {l: A[l, "u16"][:, 1].sum() / A[l, "u16"][:, 0].sum() for l in ("eng", *L)}; o["P"] = np.array([np.log(B[l][0] * B[l][1] / C[l] / (B["eng"][0] * B["eng"][1] / C["eng"])) for l in L]); return o
ti = lambda v: (np.mean(v), np.mean(v) - T5[len(v)] * np.std(v, ddof=1) / len(v) ** .5, np.mean(v) + T5[len(v)] * np.std(v, ddof=1) / len(v) ** .5); s3 = lambda v: "{:+.3f} [{:+.3f}, {:+.3f}]".format(*v)
big = dict(Falcon3="falcon3-10b", OLMo2="olmo-2-13b", Nemo="nemo-12b", Phi4="phi-4-14b", Gemma3="gemma-3-12b-pt", Qwen3="qwen3-14b"); M = {k: model(f"data/{v}.legacy32") for k, v in big.items()}; print("big", git("rev-parse", "--short", REF).strip())
for k, m in M.items():
    e = .552 * m["P"]; d = m[0][:, 0]; b = np.nanpercentile(m[0].mean(0), [2.5, 97.5]); print(f"{k:8s} per token {d.mean():+.3f} [{b[0]:+.3f}, {b[1]:+.3f}] same text {m[1][:, 0].mean():+.3f} |", " ".join(f"{l} {x:+.2f}/{y:+.2f}" for l, x, y in zip(L, d, m[1][:, 0])), f"| forecast error {abs(e - d).mean():.3f}, constant 0.186: {abs(d - .186).mean():.3f}, dearest {L[d.argmax()]} guessed {L[e.argmax()]}")
f = R.fit(np.array([m[0][:, 0] for m in M.values()]), np.array([m["X"] for m in M.values()]), np.array([m["T"] for m in M.values()]), list(M))
for n in ("plain", "language_constants"): print("V1", n, f"{f[n]['coef']:+.2f} [{f[n]['lo']:+.2f}, {f[n]['hi']:+.2f}] without each", {k: round(v, 2) for k, v in f[n]["without_family"].items()})
print("V1 verdict", f["verdict"]); print("V2 per token", s3(ti([m[0][:, 0].mean() for m in M.values()])), "| same text", s3(ti([m[1][:, 0].mean() for m in M.values()])), "| same text cells below zero", sum(int((m[1][:, 0] < 0).sum()) for m in M.values()), "of 42")
S = {k: model(f"data_small/{v}.legacy32") for k, v in dict(Qwen3="qwen3-1.7b", Gemma3="gemma-3-4b-pt", OLMo2="olmo-2-1b", Falcon3="falcon3-3b").items()}
for t, n in ((0, "per token"), (1, "same text")): v = {k: M[k][t][:, 0].mean() - S[k][t][:, 0].mean() for k in S}; print("V3 large minus small,", n, {k: round(float(x), 3) for k, x in v.items()}, s3(ti(list(v.values()))))
for a, b, l in (("gemma-3-12b-it", "mamaylm-12b", "ukr"), ("nemo-12b", "pllum-12b", "pol")):
    A, Z = model(f"data/{a}.legacy32"), model(f"data/{b}.legacy32"); i = L.index(l); print(f"{b} against {a}: {l} surcharge {A[0][i, 0]:+.3f} -> {Z[0][i, 0]:+.3f}; KL at 16 levels after / before", {x: round(float(Z["KL"][x] / A["KL"][x]), 2) for x in A["KL"]})
m = model("data/gemma-3-27b-pt.legacy32"); d, e = m[0][:, 0], .552 * m["P"]; b = np.nanpercentile(m[0].mean(0), [2.5, 97.5])   # V5, one model, description only
print(f"27B (not in V1-V4) per token {d.mean():+.3f} [{b[0]:+.3f}, {b[1]:+.3f}] same text {m[1][:, 0].mean():+.3f} |", " ".join(f"{l} {x:+.2f}/{y:+.2f}" for l, x, y in zip(L, d, m[1][:, 0])), f"| forecast error {abs(e - d).mean():.3f}, constant 0.186: {abs(d - .186).mean():.3f}, dearest {L[d.argmax()]} guessed {L[e.argmax()]}")
print("Gemma-3 by size, same text, mean of seven, interval over windows:", {k: "{:+.3f} [{:+.3f}, {:+.3f}]".format(z[1][:, 0].mean(), *np.nanpercentile(z[1].mean(0), [2.5, 97.5])) for k, z in (("4B", S["Gemma3"]), ("12B", M["Gemma3"]), ("27B", m))}, "| KL per token of English at 16 levels", {k: round(float(z["KL"]["eng"]), 4) for k, z in (("4B", S["Gemma3"]), ("12B", M["Gemma3"]), ("27B", m))}, "mean of seven", {k: round(float(np.mean([z["KL"][l] for l in L])), 4) for k, z in (("4B", S["Gemma3"]), ("12B", M["Gemma3"]), ("27B", m))})
z = model("data/gemma-3-27b-pt.legacy32", 16); print("27B without window 16 in all languages, after the data:", *(f"{n} {z[t][:, 0].mean():+.3f} [{np.nanpercentile(z[t].mean(0), 2.5):+.3f}, {np.nanpercentile(z[t].mean(0), 97.5):+.3f}]" for t, n in ((0, "per token"), (1, "same text"))))
