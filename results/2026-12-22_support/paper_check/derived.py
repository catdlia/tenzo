#!/usr/bin/env python3
"""Numbers of the paper that stand in no result JSON, recomputed from the per-window data of this branch.
Run from the repository root: python3 results/2026-12-22_support/paper_check/derived.py   (about 10 s)"""
import csv, glob, itertools, sys
import numpy as np
sys.path.insert(0, "scripts"); import bits_analyze as A
S, O = "results/2026-12-22_support", "results/2026-12-22_bits"
LG = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell"); G = (8, 11, 16, 23, 32, 64)
C = np.vstack([np.ones(32), np.random.default_rng(7).multinomial(32, np.ones(32) / 32, 4000)])
def find(m): return [p for p in glob.glob(f"{S}/data/{m}.*/windows.csv") + glob.glob(f"{O}/data/{m}.*/windows.csv") if ".rot" not in p][0]
def cache(m, corpus="ntrex"):
    t = {}
    for r in csv.DictReader(open(find(m))):
        if r["corpus"] == corpus and r["variant"] == "a" and not r["partner"] and r["scheme"][:1] == "u":
            t.setdefault((r["lang"], int(r["scheme"][1:])), np.zeros((4, 32)))[:, int(r["window"])] = [float(r[k]) for k in ("n", "kl", "nfp", "nq")]
    return t
def files(d, kcol="kl_sum", pick=None):
    t = {}
    for f in glob.glob(f"{d}/ntrex*_*.csv"):
        lang = f[:-4].split("_")[-1]
        for r in csv.DictReader(open(f)):
            if pick and r["scheme"] != pick or not pick and r["scheme"][0] != "w": continue
            t.setdefault((lang, 16 if pick else int(r["scheme"][1:])), np.zeros((2, 32)))[:, int(r["window"])] = [float(r["n"]), float(r[kcol])]
    return t
weights = lambda m: files((glob.glob(f"{S}/wq_siblings/{m}.*") + glob.glob(f"{S}/wq_da13/{m}.*") + glob.glob(f"{S}/wq/{m}.*"))[0])
def per(t, l, L=16): return (C @ t[l, L][1]) / (C @ t[l, L][0])
def delta(t, l, text=False, ref=16):
    en = per(t, "eng", ref)
    if text: en = en * (C @ t["eng", 16][0]) / (C @ t[l, 16][0])
    lv = [L for L in G if (l, L) in t]; b, _ = A.b_at(en, np.log2(lv), np.log(np.stack([per(t, l, L) for L in lv], -1)))
    return np.clip(b - np.log2(ref), -1 if ref == 16 else -9, 2 if ref == 16 else 9)
half = lambda t, l: np.log2(per(t, l)) / 2
ci = lambda v: f"{v[0]:+.3f} [{np.nanpercentile(v[1:], 2.5):+.3f}, {np.nanpercentile(v[1:], 97.5):+.3f}]"
def boot(D, fam, seed=1):   # models x draws -> family mean; families resampled only (as the paper says) and with windows
    F = np.stack([D[[f == g for f in fam]].mean(0) for g in sorted(set(fam))]); p = np.random.default_rng(seed).integers(0, len(F), (C.shape[0] - 1, len(F)))
    w = np.take_along_axis(F[:, 1:].T, p, 1).mean(1); o = F[:, 0][p].mean(1); q = lambda x: f"[{np.percentile(x, 2.5):+.3f}, {np.percentile(x, 97.5):+.3f}]"
    return f"{F[:, 0].mean():+.3f} families {q(o)} with windows {q(w)}"

print("== siblings table: second minus first, effect, placebo")
for nm, a, b, la, lb in (("4b", "mamaylm-4b", "bggpt-4b", "ukr", "bul"), ("9b", "mamaylm-9b", "bggpt-9b", "ukr", "bul"), ("7b", "bielik-7b", "leolm-7b", "pol", "deu"), ("llama2", "qra-7b", "leolm-llama2-7b", "pol", "deu")):
    for what, x, y in (("ntrex", cache(a), cache(b)), ("wmt24pp", cache(a, "wmt24pp"), cache(b, "wmt24pp")), ("weights", weights(a), weights(b))):
        d = {l: delta(y, l) - delta(x, l) for l in LG if (l, 16) in x and (l, 16) in y}; un = [l for l in d if l not in (la, lb)]
        pl = max(((abs(d[i] - d[j])[0] / 2, i, j) for i, j in itertools.combinations(un, 2)), default="-"); eff = (d[la] - d[lb]) / 2
        over = np.mean(eff[1:] > np.max([abs(d[i] - d[j])[1:] / 2 for i, j in itertools.combinations(un, 2)], 0)) if len(un) > 1 else np.nan
        print(nm, what, " ".join(f"{l} {v[0]:+.2f}" for l, v in d.items()), "| effect", ci(eff), "| placebo", pl, f"effect above in {over:.2f}")
print("== who pays: own fall, rise in the sibling, own share (half log2 KL per token, no English) ; anchored")
for nm, base, a, b, la, lb in (("4b it", "gemma-3-4b-it", "mamaylm-4b", "bggpt-4b", "ukr", "bul"), ("4b pt", "gemma-3-4b-pt", "mamaylm-4b", "bggpt-4b", "ukr", "bul"), ("9b", "gemma-2-9b-it", "mamaylm-9b", "bggpt-9b", "ukr", "bul"), ("7b", "mistral-7b", "bielik-7b", "leolm-7b", "pol", "deu"), ("llama2", "llama-2-7b", "qra-7b", "leolm-llama2-7b", "pol", "deu")):
    for what, f in (("ntrex", cache), ("wmt24pp", lambda m: cache(m, "wmt24pp")), ("weights", weights)):
        try: x, y, z = f(base), f(a), f(b); x["eng", 16], x[la, 16]
        except (IndexError, KeyError): continue
        for k, h in (("raw", half), ("anchored", delta)):
            own = -((h(y, la) - h(x, la)) + (h(z, lb) - h(x, lb))) / 2; oth = ((h(z, la) - h(x, la)) + (h(y, lb) - h(x, lb))) / 2
            print(nm, what, k, "own", ci(own), "by language", f"{-(h(y, la) - h(x, la))[0]:+.2f} {-(h(z, lb) - h(x, lb))[0]:+.2f}", "| sibling", ci(oth), "| share", ci(own / (own + oth)))
print("== pool of 19, 13 families")
P = {"eurollm-1.7b": "EuroLLM", "falcon3-3b": "Falcon3", "gemma-2-2b-it": "Gemma-2", "gemma-2-9b-it": "Gemma-2", "gemma-3-12b-pt": "Gemma-3", "gemma-3-4b-it": "Gemma-3", "gemma-3-4b-pt": "Gemma-3", "granite-3.3-2b": "Granite", "llama-3.1-8b": "Llama-3", "llama-3.2-1b": "Llama-3", "llama-3.2-3b": "Llama-3", "mistral-7b": "Mistral", "olmo-2-1b": "OLMo-2", "phi-4-mini": "Phi", "qwen3-14b": "Qwen3", "qwen3-1.7b": "Qwen3", "salamandra-2b": "Salamandra", "smollm3-3b": "SmolLM3", "tinyllama-1.1b": "TinyLlama"}
T = {m: cache(m) for m in P}; fam = list(P.values())
tot = np.stack([[delta(t, l, True) for l in LG] for t in T.values()]); tok = np.stack([[np.log2((C @ t[l, 16][0]) / (C @ t["eng", 16][0])) / 2 for l in LG] for t in T.values()]); rest = tot - tok
ptk = np.stack([[delta(t, l) for l in LG] for t in T.values()])
for n, v in (("same text", tot), ("tokens", tok), ("rest", rest), ("per token", ptk)): print(f"{n:10s}", boot(v.mean(1), fam), "| below zero", int((v[:, :, 0] < 0).sum()), "of", v[:, :, 0].size)
print("token share", boot(tok.mean(1), fam).split()[0], "/", boot(tot.mean(1), fam).split()[0], "| rest without instruct", boot(rest.mean(1)[[m not in ("gemma-2-2b-it", "gemma-2-9b-it", "gemma-3-4b-it", "phi-4-mini") for m in P]], [f for m, f in P.items() if m not in ("gemma-2-2b-it", "gemma-2-9b-it", "gemma-3-4b-it", "phi-4-mini")]))
print("rest by language", {l: round(float(np.mean([rest[[f == g for f in fam], i, 0].mean() for g in set(fam)])), 3) for i, l in enumerate(LG)})
o = [i for i, l in enumerate(LG) if l != "deu"]; print("rest against German", boot((rest[:, o] - rest[:, :1]).mean(1), fam))
print("Slavic minus Turkish", boot((tot[:, [1, 2, 3, 4]].mean(1) - tot[:, 5]), fam)); print("per token by model", {m: round(float(v), 2) for m, v in zip(P, ptk[:, :, 0].mean(1)) if v < 0}, "same text qwen3-14b", ci(tot[list(P).index("qwen3-14b")].mean(0)))
q = cache("qwen3-8b"); print("qwen3-8b same text", ci(np.mean([delta(q, l, True) for l in LG], 0)), "below zero", sum(delta(q, l, True)[0] < 0 for l in LG), {r: ci(np.mean([delta(q, l, True, r) for l in LG], 0)) for r in (8, 11, 23, 32)}, "per token", ci(np.mean([delta(q, l) for l in LG], 0)))
print("== table of costs: tokens, cache, weights, Q4_K_M relative to English, same text")
rows = []
for m in ("falcon3-3b", "gemma-2-2b-it", "granite-3.3-2b", "phi-4-mini", "salamandra-2b", "tinyllama-1.1b"):
    c, w, g = cache(m), weights(m), files(f"{S}/gguf/{m}.cuda", pick="Q4_K_M"); r = lambda t, k: np.exp(np.mean([np.log(t[l, 16][k].sum() / t["eng", 16][k].sum()) for l in LG]))
    rows.append([r(c, 0), r(c, 1), r(w, 1), r(g, 1)]); print(f"{m:16s}", " ".join(f"{v:.2f}" for v in rows[-1]), "token share of ln KL, cache", round(np.log(rows[-1][0]) / np.log(rows[-1][1]), 4))
print("all six", np.round(np.exp(np.log(rows).mean(0)), 2))
print("== Q4_K_M against our 16 levels, one formula; 7B Ukrainian and German")
for nm, a, b, la, lb in (("4b", "mamaylm-4b", "bggpt-4b", "ukr", "bul"), ("9b", "mamaylm-9b", "bggpt-9b", "ukr", "bul"), ("7b", "bielik-7b", "leolm-7b", "pol", "deu")):
    e = []
    for x, y in ((weights(a), weights(b)), tuple(files(f"{S}/gguf_da12/{m}.cuda", pick="Q4_K_M") for m in (a, b))):
        k = lambda t, l: half(t, l) - half(t, "eng"); d = {l: k(y, l) - k(x, l) for l in LG if (l, 16) in x and (l, 16) in y}; e.append((d[la] - d[lb]) / 2)
    print(nm, "grid", ci(e[0]), "Q4_K_M", ci(e[1]), "grid minus Q4_K_M", ci(e[0] - e[1]), "| ukr minus deu" if nm == "7b" else "", ci(d["ukr"] - d["deu"]) if nm == "7b" else "")
print("== rise of NLL over KL, non-English cells: median [quartiles]; English median")
for corpus in ("ntrex", "wmt24pp"):
    for L in (16, 8):
        R, E = [], []
        for m in P:
            t = cache(m, corpus)
            for (l, k), v in t.items():
                if k == L: (E if l == "eng" else R).append((v[3] - v[2]).sum() / v[1].sum())
        print(corpus, L, len(R), "median %.4f quartiles [%.2f, %.2f]" % (np.median(R), *np.percentile(R, [25, 75])), "English %.2f" % np.median(E), "models", len(E))
print("== further single numbers")
x, y = cache("qra-7b"), cache("leolm-llama2-7b"); d = {l: delta(y, l) - delta(x, l) for l in LG}; un = ("ces", "bul", "ukr", "tur", "ell")
print("llama2 effect minus largest untaught contrast", ci((d["pol"] - d["deu"]) / 2 - np.max([abs(d[i] - d[j]) / 2 for i, j in itertools.combinations(un, 2)], 0)), "the fixed pair ukr-ell", ci((d["pol"] - d["deu"]) / 2 - abs(d["ukr"] - d["ell"]) / 2))
k = lambda t, l: per(t, l)
def refdelta(t, l, ref):                      # bits at which l loses on the same text as much as ref at 16 levels; minus the token part against ref
    en = per(t, ref) * (C @ t[ref, 16][0]) / (C @ t[l, 16][0]); lv = [L for L in G if (l, L) in t]; b, _ = A.b_at(en, np.log2(lv), np.log(np.stack([per(t, l, L) for L in lv], -1)))
    return np.clip(b - 4, -1, 2) - np.log2((C @ t[l, 16][0]) / (C @ t[ref, 16][0])) / 2
for ref in ("deu", "ces", "ell"): print("rest against", ref, "own crossing, six other languages", boot(np.stack([np.mean([refdelta(t, l, ref) for l in LG if l != ref], 0) for t in T.values()]), fam))
b7, a7, z7 = cache("mistral-7b"), cache("bielik-7b"), cache("leolm-7b"); h = lambda u, v, l: half(u, l) - half(v, l); u5 = ("ces", "bul", "ukr", "tur", "ell")
print("7B ntrex: German in Bielik", ci(h(a7, b7, "deu")), "untaught there", ci(np.mean([h(a7, b7, l) for l in u5], 0)), "| Polish in LeoLM", ci(h(z7, b7, "pol")), "untaught", ci(np.mean([h(z7, b7, l) for l in u5], 0)))
g = {l: h(z7, a7, l)[0] for l in (*LG, "eng")}; print("LeoLM minus Bielik, no reference", {l: round(float(v), 2) for l, v in g.items()}, "largest untaught contrast with English", round(max(abs(g[i] - g[j]) / 2 for i, j in itertools.combinations((*u5, "eng"), 2)), 2))
m5 = np.mean([h(z7, a7, l) for l in u5], 0); print("against five untaught: PL", ci(h(z7, a7, "pol") - m5), "DE", ci(m5 - h(z7, a7, "deu")))
wb, wa = weights("mistral-7b"), weights("bielik-7b"); print("weights, Ukrainian in Bielik over the base, KL ratio", round(float(4 ** h(wa, wb, "ukr")[0]), 2))
t9 = (cache("mamaylm-9b"), cache("bggpt-9b"))
keep = np.ones(32); best = None
for w in range(32):
    c0 = C.copy(); C[:, w] = 0; q = {l: float((delta(t9[1], l) - delta(t9[0], l))[0]) for l in LG}; C[:] = c0
    pl = max(abs(q[i] - q[j]) / 2 for i, j in itertools.combinations([l for l in LG if l not in ("ukr", "bul")], 2)); best = min(best or (9,), (round(pl, 3), w, round((q["ukr"] - q["bul"]) / 2, 3)))
print("9B ntrex without one window: smallest placebo, window, effect", best)
M7 = ("gemma-2-2b-it", "gemma-2-9b-it", "gemma-3-4b-it", "mistral-7b", "tinyllama-1.1b", "falcon3-3b", "phi-4-mini")
print("seven models", {(c, l): round(float(np.mean([np.mean([delta(cache(m, c), l, True)[0] for m in M7 if P[m] == f]) for f in {P[m] for m in M7}])), 3) for c in ("ntrex", "wmt24pp") for l in ("pol", "ces")})
# correction for output sensitivity needs p2 sums: mean 1 - sum p^2 per language from the weight files (fp pass, same windows)
def p2(m):
    o = {}
    for f in glob.glob((glob.glob(f"{S}/wq_siblings/{m}.*") + glob.glob(f"{S}/wq_da13/{m}.*"))[0] + "/ntrexwq_*.csv"):
        r = [r for r in csv.DictReader(open(f)) if r["scheme"] == "w16"]; o[f[:-4].split("_")[-1]] = (C[:1] @ [float(i["p2_sum"]) for i in r]) / (C[:1] @ [float(i["n"]) for i in r])
    return o
for nm, a, b, la, lb in (("4b", "mamaylm-4b", "bggpt-4b", "ukr", "bul"), ("9b", "mamaylm-9b", "bggpt-9b", "ukr", "bul"), ("7b", "bielik-7b", "leolm-7b", "pol", "deu")):
    e = {m: (lambda t, p: {l: delta(t, l)[0] - np.log2((1 - p[l][0]) / (1 - p["eng"][0])) / 2 for l in (la, lb)})(cache(m), p2(m)) for m in (a, b)}
    print(nm, "effect after the correction", round(float((e[b][la] - e[a][la] + e[a][lb] - e[b][lb]) / 2), 3))
print("LeoLM minus Bielik, no reference: largest contrast, unrounded", max((abs(g[i] - g[j]) / 2, i, j) for i, j in itertools.combinations((*u5, "eng"), 2)))
print("7B weights on windows 23-31 (no no-break spaces)", end=" "); keep = np.zeros(32); keep[23:] = 1; C[:] = np.vstack([keep, np.pad(np.random.default_rng(7).multinomial(9, np.ones(9) / 9, 4000), ((0, 0), (23, 0)))])
x, y = weights("bielik-7b"), weights("leolm-7b"); print(ci((delta(y, "pol") - delta(x, "pol") + delta(x, "deu") - delta(y, "deu")) / 2))
