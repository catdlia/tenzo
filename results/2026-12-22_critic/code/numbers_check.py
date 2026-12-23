"""Second count of paper/numbers_short.md (A, B, V, G rows) from window sums. python numbers_check.py DIR DA6_DIR   DIR also holds results/2026-12-23_big/data and the 9B rotations -> ../numbers_check.json"""
import csv, json, pathlib, sys
import numpy as np
import crit as K
root, da6 = pathlib.Path(sys.argv[1]), sys.argv[2]; sys.argv = ["x", str(root)]
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()): import leaveout as L
from scipy.stats import t as TD
LG, C, NB = L.LG, L.C, L.NB; O = {}; r3 = lambda v: [round(float(x), 3) for x in v]
def table(d, corpus="ntrex", col="kl"):
    t = {}
    for r in csv.DictReader(open(d / "windows.csv")):
        if r["corpus"] == corpus and r["variant"] == "a" and not r["partner"] and r["scheme"][0] == "u" and r["scheme"][1:].isdigit(): t.setdefault((r["lang"], int(r["scheme"][1:])), []).append((int(r["window"]), float(r["n"]), float(r[col])))
    return {k: np.array(sorted(v))[:, 1:] for k, v in t.items()}
def sur(T, C=C, langs=LG):       # per token, same text, tokens [lang, B]
    e = np.log((C @ T["eng", 16][:, 1]) / (C @ T["eng", 16][:, 0])); o = []
    for l in langs:
        lv = [x for x in K.GRID if (l, x) in T]; y = np.stack([np.log((C @ T[l, x][:, 1]) / (C @ T[l, x][:, 0])) for x in lv], -1); r = np.log((C @ T[l, 16][:, 0]) / (C @ T["eng", 16][:, 0])); b = np.log2(lv); o.append((K.crossing(b, y, e)[0] - 4, K.crossing(b, y, e - r)[0] - 4, r / np.log(4)))
    return np.array(o).transpose(1, 0, 2)
g = np.random.default_rng(3)
def ci(f):                       # f [families]: point, bootstrap over families only (as the paper does), t
    f = np.asarray(f, float); n = len(f); b = f[g.integers(0, n, (20000, n))].mean(1); h = TD.ppf(.975, n - 1) * f.std(ddof=1) / n ** .5; return r3((f.mean(), *np.percentile(b, [2.5, 97.5]), f.mean() - h, f.mean() + h))
D = lambda n: next(p for p in root.glob("results/2026-12-2*/data/*") if p.name in (n + ".legacy32", n + ".fp32") and "big" not in str(p)); S0 = lambda x: x[..., 0]
fm = lambda x: L.fam(x)[..., 0]; tot, tok, one = fm(L.same), fm(L.tok), fm(L.one); rest = tot - tok; u = LG.index("ukr"); s4 = [LG.index(x) for x in ("ces", "pol", "bul", "ukr")]; tr = LG.index("tur")
O["A1 total"], O["A2 tokens"], O["A3 rest"], O["B5 per token"] = (ci(x.mean(1)) for x in (tot, tok, rest, one)); O["below zero of 133"] = dict(total=int((S0(L.same) < 0).sum()), rest=int((S0(L.same - L.tok) < 0).sum()), per_token=int((S0(L.one) < 0).sum()))
O["A5 UK total, tokens, rest"] = [ci(x[:, u]) for x in (tot, tok, rest)]; O["A6"] = dict(zip(LG, r3(tot.mean(0)))); O["A7 Slavic - TR total, rest"] = [ci(x[:, s4].mean(1) - x[:, tr]) for x in (tot, rest)]; O["B4 UK per token"] = ci(one[:, u])
kr = np.array([[np.log(T[l, 16][:, 1].sum() / T["eng", 16][:, 1].sum()) for l in LG] for T in (L.D[m][1] for m in L.MS)])[..., None]; kf = fm(kr); tf = tok * np.log(4)
O["A8 KL ratio text UK, seven; token UK, seven"] = r3(np.exp((kf[:, u].mean(), kf.mean(), (kf - tf)[:, u].mean(), (kf - tf).mean())))
big = {p.name.split(".legacy32")[0]: p for p in root.glob("results/2026-12-23_big/data/*")}; bs = {n: sur(table(big[n])) for n in ("falcon3-10b", "olmo-2-13b", "nemo-12b", "phi-4-14b", "gemma-3-12b-pt", "qwen3-14b", "gemma-3-27b-pt")}
z = bs.pop("gemma-3-27b-pt")[1]; O["A9 27B"] = r3((z[:, 0].mean(), *np.percentile(z.mean(0)[1:], [2.5, 97.5]))); O["A10 six"] = dict(mean_t=ci([v[1, :, 0].mean() for v in bs.values()]), below=int(sum((v[1, :, 0] < 0).sum() for v in bs.values())))
P = {"EuroLLM": ["eurollm-1.7b"], "Gemma-2": ["gemma-2-9b-it", "mamaylm-9b", "bggpt-9b"], "Gemma-3": ["gemma-3-4b-pt", "gemma-3-12b-pt"], "Llama-3": ["llama-3.2-3b", "llama-3.1-8b"], "OLMo-2": ["olmo-2-1b"], "Qwen3": ["qwen3-1.7b", "qwen3-14b"], "SmolLM3": ["smollm3-3b"]}
A = {m: sur(table(D(m)))[0] for ms in P.values() for m in ms}; V = np.stack([np.mean([A[m] for m in ms], 0) for ms in P.values()]); pick = g.integers(0, 7, (NB - 1, 7)); o = O["B1-B3 pool of 12"] = {}
for j, l in enumerate(LG):
    b = V[:, j][pick, np.arange(1, NB)[:, None]].mean(1); q = [V[:, j, 0].mean(), *np.percentile(b, [2.5, 97.5])]; sh = np.mean([A[m][j, 0] > 0 for m in A]); o[l] = [*r3(q), round(float(sh), 2), "спростовано" if q[2] < .1 else "підтверджено" if q[1] > 0 and sh >= .75 else "невизначено"]
O["seven families without the two adapted 9B, UK"] = r3([np.mean([np.mean([A[m][u, 0] for m in ms if m not in ("mamaylm-9b", "bggpt-9b")]) for ms in P.values()])])
W, Kc = [], []; wt, ct = [], []; cor = lambda a, b: float(np.corrcoef(a, b)[0, 1])
for m in K.NEW:
    t = {}; d = next((pathlib.Path(da6) / "results/2026-12-22_support/wq").glob(m + ".*"))
    for l in ("eng", *LG):
        for r in csv.DictReader(open(d / f"ntrexwq_{l}.csv")):
            if r["scheme"][0] == "w": t.setdefault((l, int(r["scheme"][1:])), []).append((int(r["window"]), float(r["n"]), float(r["kl_sum"])))
    a, b = sur({k: np.array(sorted(v))[:, 1:] for k, v in t.items()}, C[:1])[..., 0], sur(table(D(m)), C[:1])[..., 0]; W.append(a[0]); Kc.append(b[0]); wt.append(a[1].mean()); ct.append(b[1].mean())
O["V1 r"] = r3([np.mean([cor(a, b) for a, b in zip(W, Kc)])]); O["V4 other models"] = r3([np.mean([cor(W[i], Kc[j]) for i in range(6) for j in range(6) if i != j])]); O["V5 same text weights, cache"] = [ci(wt), ci(ct)]
def sib(sfx): f = {m: sur(table(next(p for p in root.glob("results/2026-12-22_*/data*/*") if p.name == f"{m}.legacy32{sfx}")), C[:1], ("ukr", "bul"))[0, :, 0] for m in ("mamaylm-9b", "bggpt-9b")}; return ((f["bggpt-9b"][0] - f["mamaylm-9b"][0]) + (f["mamaylm-9b"][1] - f["bggpt-9b"][1])) / 2
O["G4 rotations"] = r3([sib(s) for s in ("", ".rotpre1", ".rotpre2")])
PR = [*[(b, a, x) for b, a, x, _ in K.PAIRS], ("gemma-2-9b-it", "mamaylm-9b", "ukr"), ("gemma-2-9b-it", "bggpt-9b", "bul"), ("llama-3.1-8b", "pllum-8b", "pol")]
for c in ("ntrex", "wmt24pp"):
    f, dd = {}, []
    for b, a, x in PR:
        tb, ta = table(D(b), c), table(D(a), c); ls = [l for l in LG if (l, 16) in tb and (l, 16) in ta]
        if x not in ls: continue
        d = sur(tb, C[:1], ls)[0, :, 0] - sur(ta, C[:1], ls)[0, :, 0]; i = ls.index(x); f[a] = round(float(d[i]), 3); no = {x} | ({"ces", "bul", "ukr"} if a == "pllum-8b" else set()); dd.append(d[i] - np.mean([d[j] for j, l in enumerate(ls) if l not in no]))   # rule D2: other taught languages are not controls
    O[f"G7 {c}"] = dict(pairs=len(dd), did=ci(dd), fall=f)
N = json.load(open(K.HERE / "needle_cure.json")); O["D1"] = {c: round(float(np.mean(list(v.values()))), 1) for c, v in N["accuracy"].items()}
if __name__ == "__main__": (K.HERE / "numbers_check.json").write_text(json.dumps(O, indent=1, ensure_ascii=False)); [print(k, json.dumps(v, ensure_ascii=False)) for k, v in O.items()]
