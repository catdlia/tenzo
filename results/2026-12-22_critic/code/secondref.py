"""C12 (plan f8613cfb): German, then Czech, in place of English. Description only. python secondref.py -> ../secondref.json
Own reading of windows.csv through `git show`; bits at which the loss of a language equals the loss of the REFERENCE at 16 levels, minus 4."""
import csv, io, json, pathlib, subprocess as sp
import numpy as np
from scipy.stats import spearmanr
H = pathlib.Path(__file__).resolve().parent; g = lambda *a: sp.run(["git", "-C", str(H), *a], capture_output=True, text=True, check=True).stdout
B, G = "origin/claude/2026-12-22-bits", "origin/claude/2026-12-23-big"; AL = ("eng", "deu", "ces", "pol", "bul", "ukr", "tur", "ell"); NB = 10000
POOL = "eurollm-1.7b.legacy32 smollm3-3b.legacy32 gemma-3-4b-pt.legacy32 gemma-3-12b-pt.legacy32 llama-3.1-8b.legacy32 llama-3.2-3b.legacy32 qwen3-1.7b.legacy32 qwen3-14b.legacy32 olmo-2-1b.fp32 gemma-2-9b-it.legacy32 falcon3-3b.legacy32 gemma-2-2b-it.legacy32 gemma-3-4b-it.legacy32 granite-3.3-2b.legacy32 llama-3.2-1b.legacy32 mistral-7b.legacy32 phi-4-mini.legacy32 salamandra-2b.legacy32 tinyllama-1.1b.fp32".split()
BIG = "falcon3-10b olmo-2-13b nemo-12b phi-4-14b".split(); names = set(g("ls-tree", "-r", "--full-tree", "--name-only", B).split())
def read(ref, d, corpus="ntrex"):
    T = {}
    for r in csv.DictReader(io.StringIO(g("show", f"{ref}:{d}/windows.csv"))):
        if r["corpus"] == corpus and r["variant"] == "a" and not r["partner"] and r["scheme"][0] == "u": T.setdefault((r["lang"], int(r["scheme"][1:])), np.full((32, 2), np.nan))[int(r["window"])] = float(r["n"]), float(r["kl"])
    assert all(np.isfinite(v).all() for v in T.values()); return T, json.loads(g("show", f"{ref}:{d}/meta.json"))["family"]
def cross(T, l, t, W, token):           # -> bits - 4, outside the measured levels?
    S = sorted(L for x, L in T if x == l); x = np.log2(S); y = np.stack([np.log(W @ T[l, L][:, 1]) - (np.log(W @ T[l, L][:, 0]) if token else 0) for L in S], 1)
    i = np.clip((y > t[:, None]).cumsum(1).argmax(1), 0, len(S) - 2); i = np.where((y > t[:, None]).any(1), i, 0); k = np.arange(len(y)); b = x[i] + (y[k, i] - t) / (y[k, i] - y[k, i + 1]) * (x[i + 1] - x[i]); return b - 4, (b < x[0]) | (b > x[-1])
def table(T, ref, W, token=False):
    t = np.log(W @ T[ref, 16][:, 1]) - (np.log(W @ T[ref, 16][:, 0]) if token else 0); z = [cross(T, l, t, W, token) for l in AL]; return np.stack([a for a, _ in z]), np.stack([b for _, b in z])
one = np.ones((1, 32)); D = {}; FAM = {}
for m in POOL: D[m], FAM[m] = read(B, next(d for d in (f"results/2026-12-22_support/data/{m}", f"results/2026-12-22_bits/data/{m}") if d + "/windows.csv" in names))
def fm(v, ms):                          # v [models] -> family means
    F = sorted({FAM[m] for m in ms}); return np.array([np.mean([x for x, m in zip(v, ms) if FAM[m] == f]) for f in F])
def fb(v, ms): f = fm(v, ms); b = f[np.random.default_rng(0).integers(0, len(f), (NB, len(f)))].mean(1); return [round(float(x), 3) for x in (f.mean(), *np.percentile(b, [2.5, 97.5]))]
R = {}; base = None
for ref in ("eng", "deu", "ces"):
    ms = list(D); Z = [table(D[m], ref, one) for m in ms]; tot = np.stack([z[0][:, 0] for z in Z]); ext = np.stack([z[1][:, 0] for z in Z]); n = np.array([[D[m][l, 16][:, 0].sum() for l in AL] for m in ms]); tok = np.log(n / n[:, [AL.index(ref)]]) / np.log(4); rest = tot - tok; pt = np.stack([table(D[m], ref, one, True)[0][:, 0] for m in ms])
    if ref == "eng": base = tot
    six = [i for i, l in enumerate(AL) if l not in ("eng", ref)]; o = R[ref] = {"other languages": [AL[i] for i in six]}
    # slope of each model between 16 and 32 levels, mean over the languages, in place of the factor 4
    s = np.array([np.mean([np.log(D[m][l, 16][:, 1].sum() / D[m][l, 32][:, 1].sum()) for l in AL]) for m in ms]); rest2 = tot - tok * np.log(4) / s[:, None]
    for k, v in (("total", tot), ("tokens", tok), ("rest", rest), ("rest, measured slope", rest2), ("per token", pt)): o[k] = {"mean of others": fb(v[:, six].mean(1), ms), **{l: fb(v[:, i], ms) for i, l in enumerate(AL) if l != ref}}
    o["rest below zero"] = [int((rest[:, six] < 0).sum()), len(ms) * len(six)]; o["outside the measured levels"] = [int(ext[:, six].sum()), len(ms) * len(six)]; o["of them English"] = int(ext[:, 0].sum())
    if ext[:, six].any(): w = np.where(ext, np.nan, rest); o["rest without cells outside"] = fb(np.nanmean(w[:, six], 1), ms)
    a, b = [np.mean([fm(v[:, i], ms) for i in six], 1) for v in (base, tot)]; o["order against English reference"] = dict(means=round(float(spearmanr(a, b)[0]), 3), models_median=round(float(np.median([spearmanr(x[six], y[six])[0] for x, y in zip(base, tot)])), 3), models_min=round(float(min(spearmanr(x[six], y[six])[0] for x, y in zip(base, tot))), 3))
W = np.vstack([one, np.random.default_rng(0).multinomial(32, np.ones(32) / 32, NB)]); ci = lambda v: [round(float(x), 3) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]
for c in ("ntrex", "wmt24pp"):
    P = {m: read(G, f"results/2026-12-23_big/data_9b/{m}.legacy32", c)[0] for m in ("mamaylm-9b", "bggpt-9b")}
    for ref in ("eng", "deu", "ces"): z = {m: table(T, ref, W, True) for m, T in P.items()}; u = z["bggpt-9b"][0][5] - z["mamaylm-9b"][0][5]; b = z["mamaylm-9b"][0][4] - z["bggpt-9b"][0][4]; R[ref]["siblings " + c] = dict(U=ci(u), B=ci(b), mean=ci((u + b) / 2), outside=int(sum(x[1][[4, 5], 0].sum() for x in z.values())))
# beside, after the data: the pool with the four 10-14B models it leaves out; the 27B model window by window
for m in BIG: D[m], FAM[m] = read(G, f"results/2026-12-23_big/data/{m}.legacy32")
ms = list(D); tot = np.stack([table(D[m], "eng", one)[0][1:, 0] for m in ms]); tok = np.array([[np.log(D[m][l, 16][:, 0].sum() / D[m]["eng", 16][:, 0].sum()) / np.log(4) for l in AL[1:]] for m in ms])
R["23 models"] = dict(families=len(set(FAM.values())), total=fb(tot.mean(1), ms), tokens=fb(tok.mean(1), ms), rest=fb((tot - tok).mean(1), ms), rest_by_model={m: round(float(v), 3) for m, v in zip(ms, (tot - tok).mean(1))})
T, _ = read(G, "results/2026-12-23_big/data/gemma-3-27b-pt.legacy32"); e = T["eng", 16][:, 1]; f = lambda w: round(float(table(T, "eng", w)[0][1:, 0].mean()), 3); o = R["Gemma-3-27B"] = dict(all=f(one), share_of_English_KL_in_worst_windows=[[int(i), round(float(e[i] / e.sum()), 3)] for i in np.argsort(-e)[:3]], without_one_window={})
for i in range(32): w = one.copy(); w[0, i] = 0; o["without_one_window"][i] = f(w)
for m in ("gemma-3-12b-pt.legacy32", "gemma-3-4b-pt.legacy32", "qwen3-14b.legacy32"): x = D[m]["eng", 16][:, 1]; o[m] = [int(x.argmax()), round(float(x.max() / x.sum()), 3)]
q = [D[m]["eng", 16][:, 1].max() / D[m]["eng", 16][:, 1].sum() for m in POOL]; o["max share of one English window, median and max over 19 models"] = [round(float(v), 3) for v in (np.median(q), max(q))]
(H.parent / "secondref.json").write_text(json.dumps(R, indent=1)); print(json.dumps(R))
