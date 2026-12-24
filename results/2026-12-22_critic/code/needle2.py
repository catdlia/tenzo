"""Recount of CURE_LLAMA.md (T2b) and NEEDLE.md (L3, L4, two models) from raw answers with my own scorer. python needle2.py RAW_ROOT -> ../needle2.json
Right answer: the set of numbers above 9 in the decoded text equals the set of gold numbers and no "none" word. Gemma is not opened."""
import csv, json, pathlib, re, sys
import numpy as np
from tokenizers import Tokenizer
from scipy.stats import t as T
D = pathlib.Path(sys.argv[1]); H = pathlib.Path(__file__).resolve().parent; HF = pathlib.Path.home() / "tenzo-refs/hf-e13"; LG = ("en", "pl", "uk", "cs"); NB = 10000
NONE = {"en": ("none",), "pl": ("brak",), "uk": ("немає", "Нема", "нема"), "cs": ("žádné", "žádná")}
MOD = {"llama-3.1-8b": ("unsloth__Meta-Llama-3.1-8B", ("f16", "q5_0", "plan-k16", "plan-k0", "q4_0")), "qwen2.5-7b": ("Qwen__Qwen2.5-14B", ("f16", "q4_0"))}
R = {}; A = {}; LP = {}; W = np.vstack([np.ones(100) / 100, np.random.default_rng(7).multinomial(100, np.ones(100) / 100, NB) / 100]); ci = lambda v: [round(float(x), 3) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]
def tt(x): h = T.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5; return [round(float(v), 2) for v in (x.mean(), x.mean() - h, x.mean() + h)]
for m, (tok, conds) in MOD.items():
    tk = Tokenizer.from_file(str(HF / tok / "tokenizer.json")); d = D / f"{m}.main.8192"; off = {(r["run"], int(r["context"]), int(r["question"])): (r["type"], float(r["official"]), float(r["gold_lp"])) for r in csv.DictReader(open(d / "scores.csv"))}; n = bad = 0; o = R[m] = {}; look = {}
    for l in LG:
        gold = {c["id"]: c["gold"] for c in json.load(open(d / f"{l}.key.json"))["contexts"]}
        for c in conds:
            mk, mv, lp = np.zeros((100, 4)), np.zeros(100), []; stop = {}; dist = []; k = np.zeros(100, int); digits = 0
            for r in csv.DictReader(open(d / f"raw/{l}_{c}.tsv"), delimiter="\t"):
                i, q = int(r["context"]), int(r["question"]); g = gold[i][q]; ids = [*map(int, r["ids"].split())]; s = tk.decode(ids); stop[r["stop"]] = stop.get(r["stop"], 0) + 1; dist.append(len(set(ids)) / max(1, len(ids))); digits += bool(re.search(r"\d", s))
                if not g: continue
                ok = float({int(x) for x in re.findall(r"\d+", s) if int(x) > 9} == set(g) and not any(w in s for w in NONE[l]))
                if len(g) == 1: mk[i, k[i]] = ok; k[i] += 1; lp.append((i, float(r["gold_lp_sum"]) / int(r["gold_n"])))
                else: mv[i] = ok
                n += 1; bad += off[f"{l}_{c}", i, q][1] != ok
            assert (k == 4).all(); A[m, l, c] = 50 * mk.mean(1) + 50 * mv; LP[m, l, c] = np.array([np.mean([x for j, x in lp if j == i]) for i in range(100)]); look[f"{l}_{c}"] = dict(stop=stop, distinct_token_share=round(float(np.median(dist)), 2), answers_with_digits=digits, gold_ln_p_per_token=round(float(LP[m, l, c].mean()), 3))
    o["answers scored"], o["differs from the official scorer"] = n, bad; o["accuracy"] = {c: [round(float(A[m, l, c].mean()), 1) for l in LG] for c in conds}; o["answers"] = {k: v for k, v in look.items() if m == "qwen2.5-7b" or k.endswith("q4_0")}
    mean = lambda c, S=A: np.mean([S[m, l, c] for l in LG], 0); df = lambda a, b, S=A: dict(bootstrap=ci(W @ (mean(a, S) - mean(b, S))), t=tt(mean(a, S) - mean(b, S)))
    for c in conds[1:]: o[f"{c} - f16"] = df(c, "f16")
    if "plan-k0" in conds: o["recipe - q4_0"] = df("plan-k0", "q4_0"); o["recipe - control"] = df("plan-k0", "plan-k16"); o["ln p of the right answer: recipe - q4_0, recipe - control, q4_0 - f16"] = [ci(W @ (mean(a, LP) - mean(b, LP))) for a, b in (("plan-k0", "q4_0"), ("plan-k0", "plan-k16"), ("q4_0", "f16"))]
def gam(m, w):  # -> points, share kept (Slavic minus English, plus = Slavic lose more)
    a = {(l, c): w @ A[m, l, c] for l in LG for c in ("f16", "q4_0")}; h = {l: a[l, "f16"] - a[l, "q4_0"] for l in LG}; k = {l: a[l, "q4_0"] / a[l, "f16"] for l in LG}; return np.mean([h[l] for l in LG[1:]], 0) - h["en"], k["en"] - np.mean([k[l] for l in LG[1:]], 0)
G = {m: gam(m, W) for m in MOD}; R["two models"] = dict(L3=ci(np.mean([W @ np.mean([A[m, l, "q4_0"] - A[m, l, "f16"] for l in LG], 0) for m in MOD], 0)), L4_points=ci(np.mean([G[m][0] for m in MOD], 0)), L4_share=ci(np.mean([G[m][1] for m in MOD], 0)), Llama_only_points=ci(G["llama-3.1-8b"][0]))
(H.parent / "needle2.json").write_text(json.dumps(R, indent=1, ensure_ascii=False)); [print(k, *(f"\n   {a}: {b}" for a, b in v.items())) for k, v in R.items()]
