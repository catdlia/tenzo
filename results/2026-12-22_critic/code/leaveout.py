"""C11: the surcharge beyond tokens without one language / one family. python leaveout.py DIR (git archive of the bits branch: results/2026-12-22_{bits,support}/data/*/windows.csv) -> ../leaveout.json"""
import csv, json, pathlib, sys
import numpy as np
from scipy.stats import t as TD
import crit as K
LG = list(K.LANGS); C = K.draws(10000); NB = len(C); D = {}
FAM = {"eurollm": "EuroLLM", "falcon3": "Falcon3", "gemma-2": "Gemma-2", "gemma-3": "Gemma-3", "granite": "Granite", "llama-3": "Llama-3", "mistral": "Mistral", "olmo-2": "OLMo-2", "phi-4": "Phi", "qwen3": "Qwen3", "salamandra": "Salamandra", "smollm3": "SmolLM3", "tinyllama": "TinyLlama"}
for f in sorted(pathlib.Path(sys.argv[1]).glob("results/2026-12-22_*/data/*/windows.csv")):
    if ".rot" in f.parent.name: continue
    m = f.parent.name.split(".legacy32")[0].split(".fp32")[0]; fam = next((v for k, v in FAM.items() if m.startswith(k)), None); t = {}
    if fam is None: continue                                       # adapted models and Qwen2.5 are not in the pool
    for r in csv.DictReader(open(f)):
        if r["corpus"] == "ntrex" and r["variant"] == "a" and r["scheme"][0] == "u" and r["scheme"][1:].isdigit(): t.setdefault((r["lang"], int(r["scheme"][1:])), []).append((int(r["window"]), float(r["n"]), float(r["kl"])))
    if all((l, 16) in t for l in ("eng", *LG)): D[m] = fam, {k: np.array(sorted(v))[:, 1:] for k, v in t.items()}
MS = sorted(D); F = sorted({D[m][0] for m in MS}); per = lambda a: np.log((C @ a[:, 1]) / (C @ a[:, 0])); tok = np.empty((len(MS), 7, NB)); same = tok.copy(); one = tok.copy()
for i, m in enumerate(MS):
    T = D[m][1]; e = per(T["eng", 16])
    for j, l in enumerate(LG):
        lv = [L for L in K.GRID if (l, L) in T]; b = np.log2(lv); y = np.stack([per(T[l, L]) for L in lv], -1); r = np.log((C @ T[l, 16][:, 0]) / (C @ T["eng", 16][:, 0])); tok[i, j] = r / np.log(4)
        one[i, j] = K.crossing(b, y, e)[0] - 4; same[i, j] = K.crossing(b, y, e - r)[0] - 4
fam = lambda x: np.stack([x[[D[m][0] == f for m in MS]].mean(0) for f in F]); V = {"per token": fam(one), "rest": fam(same - tok)}; g = np.random.default_rng(1)
def est(v, lang=range(7), fams=range(len(F)), relang=False):
    v = v[list(fams)][:, list(lang)]; n, k = v.shape[:2]; p = g.integers(0, n, (NB - 1, n)); b = np.arange(1, NB)
    if relang: q = g.integers(0, k, (NB - 1, k)); d = v[p[:, :, None], q[:, None, :], b[:, None, None]].mean((1, 2))
    else: d = v.mean(1)[p, b[:, None]].mean(1)
    x = v[..., 0].mean(1); h = TD.ppf(.975, n - 1) * x.std(ddof=1) / n ** .5; return [round(float(z), 3) for z in (x.mean(), *np.percentile(d, [2.5, 97.5]), x.mean() - h, x.mean() + h)]      # point, bootstrap, t
O = dict(models=MS, families=F, order="point, bootstrap lo hi, t lo hi")
for k, v in V.items():
    o = O[k] = {"all": est(v), "languages resampled too": est(v, relang=True), "by language": {l: est(v, [j]) for j, l in enumerate(LG)}, "Slavic only": est(v, [LG.index(l) for l in ("ukr", "pol", "ces", "bul")])}
    o["without language"] = {l: est(v, [i for i in range(7) if i != j]) for j, l in enumerate(LG)}; o["without family"] = {f: est(v, fams=[i for i in range(len(F)) if i != j]) for j, f in enumerate(F)}
    P = {f"{l}, {f}": est(v, [i for i in range(7) if i != j], [i for i in range(len(F)) if i != h]) for j, l in enumerate(LG) for h, f in enumerate(F)}; w = min(P, key=lambda s: P[s][1]); o["pairs"] = dict(n=len(P), lower_above_zero=sum(x[1] > 0 for x in P.values()), t_lower_above_zero=sum(x[3] > 0 for x in P.values()), smallest_lower={w: P[w]})
    o["family means"] = dict(zip(F, np.round(v[..., 0].mean(1), 3).tolist())); o["holds"] = all(x[1] > 0 for q in ("without language", "without family") for x in o[q].values())
(K.HERE / "leaveout.json").write_text(json.dumps(O, indent=1))
print(len(MS), MS, len(F)); [print(k, "|", a, json.dumps(b)) for k in V for a, b in O[k].items()]
