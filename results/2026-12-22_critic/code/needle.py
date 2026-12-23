"""B3 / L-A5 recounted from raw answers. python needle.py RUN_DIR [--check] -> ../needle_cure.json
Own scorer: digits are read from token ids (Qwen: '0'..'9' = 15..24), the tokenizer is used only to look for the authors' "none" words; the author's tables are not used. --check compares it with scores.csv of a run and prints no accuracy by condition."""
import csv, json, pathlib, sys
import numpy as np
D = pathlib.Path(sys.argv[1]); LG = ("en", "pl", "uk", "cs"); CONDS = ("f16", "q4_0", "plan-k0", "q5_0", "plan-en55", "plan-k18"); HERE = pathlib.Path(__file__).resolve().parent
NONE = {"en": ("none",), "pl": ("brak",), "uk": ("немає", "Нема", "нема"), "cs": ("žádné", "žádná")}
from tokenizers import Tokenizer
TOK = Tokenizer.from_file(str(pathlib.Path.home() / "tenzo-refs/hf-e13/Qwen__Qwen3-4B-Base/tokenizer.json"))
def numbers(ids):            # maximal runs of two and more digit tokens (the official rule skips single digits)
    o, cur = [], ""
    for i in ids:
        if 15 <= i <= 24: cur += str(i - 15)
        elif cur: o.append(int(cur)); cur = ""
    return {n for n in o + ([int(cur)] if cur else []) if n > 9}
def scores(lang, cond):
    key = {c["id"]: c["gold"] for c in json.load(open(D / f"{lang}.key.json"))["contexts"]}; o = {}
    for r in csv.DictReader(open(D / f"raw/{lang}_{cond}.tsv"), delimiter="\t"):
        c, q = int(r["context"]), int(r["question"]); g = key[c][q]; ids = [*map(int, r["ids"].split())]; txt = TOK.decode(ids); o[c, q] = (float(len(g) > 0 and numbers(ids) == set(g) and not any(w in txt for w in NONE[lang])), r["stop"], float(r["gold_lp_sum"]))
    return o
if "--check" in sys.argv:
    S = {}; n = bad = 0
    for r in csv.DictReader(open(D / "scores.csv")):
        l, c = r["run"].split("_", 1)
        if l not in LG or r["type"] not in ("mk", "mv"): continue
        if (l, c) not in S: S[l, c] = scores(l, c)
        n += 1; d = S[l, c][int(r["context"]), int(r["question"])][0] != float(r["official"]); bad += d
        if d: print("differs:", r["run"], r["context"], r["question"], r["type"], "official", r["official"], "tags", r["in_tags_joined"])
    print("answers", n, "differ", bad); sys.exit()
have = [c for c in CONDS if all((D / f"raw/{l}_{c}.tsv").exists() for l in LG)]; assert "f16" in have
A = {(l, c): scores(l, c) for l in LG for c in have}; ctx = sorted({c for c, _ in A["en", "f16"]}); assert all({c for c, _ in a} == set(ctx) and len(a) == 6 * len(ctx) for a in A.values()), "incomplete run"
X = {k: np.array([.5 * np.mean([a[c, q][0] for q in range(4)]) + .5 * a[c, 4][0] for c in ctx]) * 100 for k, a in A.items()}; N = len(ctx)
B = np.random.default_rng(0).multinomial(N, np.ones(N) / N, 10000) / N
from scipy.stats import t as T
def diff(a, b, ls=LG, level=95.):
    d = np.mean([X[l, a] - X[l, b] for l in ls], 0); q = (100 - level) / 2; h = T.ppf(1 - q / 100, N - 1) * d.std(ddof=1) / N ** .5
    return dict(mean=round(float(d.mean()), 2), ci=[round(float(v), 2) for v in np.percentile(B @ d, [q, 100 - q])], t=[round(float(d.mean() - h), 2), round(float(d.mean() + h), 2)])
def gain(r): lo, hi = r["ci"]; return "підтверджено" if lo > 0 and r["mean"] >= 2 else "менше 2 в. п." if hi < 2 else "невизначено"
R = dict(contexts=N, conditions=have, accuracy={c: {l: round(float(X[l, c].mean()), 1) for l in LG} for c in have}, mk={c: {l: round(100 * float(np.mean([A[l, c][i, q][0] for i in ctx for q in range(4)])), 1) for l in LG} for c in have}, mv={c: {l: round(100 * float(np.mean([A[l, c][i, 4][0] for i in ctx])), 1) for l in LG} for c in have},
         cut_answers={c: {l: sum(v[1] != "eog" for v in A[l, c].values()) for l in LG} for c in have}, minus_lp={c: {l: round(-float(np.mean([A[l, c][i, q][2] for i in ctx for q in range(4)])), 3) for l in LG} for c in have})
for nm, a, b in (("T1 plan - q5_0", "plan-en55", "q5_0"), ("T2 k0 - q4_0", "plan-k0", "q4_0"), ("control k18 - q4_0", "plan-k18", "q4_0"), ("k0 - k18", "plan-k0", "plan-k18"), ("T3 k0 - plan", "plan-k0", "plan-en55"), ("q5_0 - f16", "q5_0", "f16"), ("q4_0 - f16", "q4_0", "f16"), ("plan - f16", "plan-en55", "f16")):
    if a in have and b in have: r = diff(a, b); R[nm] = {**r, **{l: diff(a, b, (l,), 98.75) for l in LG}}
if "T1 plan - q5_0" in R: R["verdict T1"] = {"all": gain(R["T1 plan - q5_0"]), **{l: gain(R["T1 plan - q5_0"][l]) for l in LG}}
if "T2 k0 - q4_0" in R:
    R["verdict T2"] = {"all": gain(R["T2 k0 - q4_0"]), **{l: gain(R["T2 k0 - q4_0"][l]) for l in LG}}
    if "k0 - k18" in R: R["layer 0 is the reason"] = R["k0 - k18"]["ci"][0] > 0
if "T3 k0 - plan" in R: lo, hi = R["T3 k0 - plan"]["ci"]; R["verdict T3"] = "не гірший на 2 в. п." if lo > -2 else "гірший" if hi < 0 else "невизначено"
if "q5_0 - f16" in R: R["nothing to cure at 5.5 bits"] = R["q5_0 - f16"]["ci"][0] > -2
if "q4_0 - f16" in R: R["harm of q4_0 proven"] = R["q4_0 - f16"]["ci"][1] < -2
def kv(c):                   # bytes of the cache from the engine's log
    s = {ln.split("size =")[1].split("MiB")[0].strip() for l in LG for ln in open(D / f"raw/{l}_{c}.log") if ln.startswith("llama_kv_cache: size")}; return sorted(s)
one = lambda l, c: float(next(ln.split("size =")[1].split("MiB")[0] for ln in open(D / f"raw/{l}_{c}.log") if ln.startswith("llama_kv_cache: size")))
R["cache_mib"] = {c: kv(c) for c in have}
if "verdict T1" in R and any(one(l, "plan-en55") > one(l, "q5_0") for l in LG): R["verdict T1"] = "без вердикту: кеш плану більший"
(HERE.parent / "needle_cure.json").write_text(json.dumps(R, indent=1, ensure_ascii=False)); [print(k, json.dumps(v, ensure_ascii=False)) for k, v in R.items()]
