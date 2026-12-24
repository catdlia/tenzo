"""Second count of core 744cfe79: B1 with 13 models (NTREX) and D6 on WMT24++ (6 models); Qwen3-8B in the same-text surcharge. -> ../b1d6.json"""
import csv, io, json, subprocess
import numpy as np
import crit as K
from secondref_io import git_show as g
B = "origin/claude/2026-12-22-bits"; N = subprocess.run(["git", "ls-tree", "-r", "--full-tree", "--name-only", B], capture_output=True, text=True, check=True).stdout.split(); C = K.draws(10000); R = {}
def path(m): return next(f for d in ("2026-12-22_bits", "2026-12-22_support") for f in N if f.startswith(f"results/{d}/data/{m}.") and f.endswith("/windows.csv") and ".rot" not in f)
def load(m, c):
    S = {}
    for r in csv.DictReader(io.StringIO(g(f"{B}:{path(m)}"))):
        if r["corpus"] == c and r["variant"] == "a" and not r["partner"] and r["scheme"][0] == "u" and r["scheme"][1:].isdigit(): S.setdefault((r["lang"], int(r["scheme"][1:])), np.full((32, 3), np.nan))[int(r["window"])] = [float(r[k]) for k in ("n", "kl", "nfp")]
    return S
def delta(S, l, text=False): G = [x for x in K.GRID if (l, x) in S]; f = lambda a, x: np.log((C @ S[a, x][:, 1]) / (1 if text else C @ S[a, x][:, 0])); return np.clip(K.crossing(np.log2(G), np.stack([f(l, x) for x in G], -1), f("eng", 16))[0] - 4, -1, 2)
FAM = {"qwen3-1.7b": "Qwen3", "qwen3-8b": "Qwen3", "qwen3-14b": "Qwen3", "llama-3.2-3b": "Llama-3", "llama-3.1-8b": "Llama-3", "gemma-3-4b-pt": "Gemma-3", "gemma-3-12b-pt": "Gemma-3", "gemma-2-9b-it": "Gemma-2", "mamaylm-9b": "Gemma-2", "bggpt-9b": "Gemma-2", "eurollm-1.7b": "EuroLLM", "smollm3-3b": "SmolLM3", "olmo-2-1b": "OLMo-2"}
D = {}
for m in FAM: S = load(m, "ntrex"); D[m] = delta(S, "ukr"); (m.startswith("qwen3") and R.setdefault("Qwen3, mean of seven languages: per token, same text", {}).update({m: [round(float(np.mean([delta(S, l, t)[0] for l in K.LANGS])), 3) for t in (False, True)]}))
def pool(ms):
    fs = sorted({FAM[m] for m in ms}); F = np.stack([np.mean([D[m] for m in ms if FAM[m] == f], 0) for f in fs]); pick = np.random.default_rng(1).integers(0, len(fs), (10000, len(fs))); b = np.take_along_axis(F[:, 1:].T, pick, 1).mean(1); lo, hi = np.percentile(b, [2.5, 97.5]); s = np.mean([D[m][0] > 0 for m in ms])
    return dict(models=len(ms), point=round(float(F[:, 0].mean()), 3), ci=[round(float(lo), 3), round(float(hi), 3)], positive=f"{sum(D[m][0] > 0 for m in ms)} of {len(ms)}", verdict="спростовано" if hi < .1 else "підтверджено" if lo > 0 and s >= .75 else "невизначено")
R["B1"] = pool(list(FAM)); R["B1 before Qwen3-8B"] = pool([m for m in FAM if m != "qwen3-8b"]); R["B1 without MamayLM and BgGPT"] = pool([m for m in FAM if m not in ("mamaylm-9b", "bggpt-9b")]); R["B1 by model"] = {m: round(float(v[0]), 3) for m, v in D.items()}
q = D["qwen3-8b"]; R["Qwen3-8B ukr"] = [round(float(x), 3) for x in (q[0], *np.percentile(q[1:], [2.5, 97.5]))]
SIX = {"tinyllama-1.1b": "TinyLlama", "gemma-2-2b-it": "Gemma-2", "gemma-2-9b-it": "Gemma-2", "mistral-7b": "Mistral", "phi-4-mini": "Phi", "falcon3-3b": "Falcon3"}
V = json.loads(g(f"{B}:results/2026-12-22_support/verdicts.json"))["D6"]["wmt24pp"]; R["core D6 models"] = list(V["by_model"])
j = json.loads(g(f"{B}:results/2026-12-22_support/wmt24pp/ids_meta.json")); ch = j.get("chars"); ch = ch.get("wmt24pp", ch); chars = {l: (sum(ch[l]) if ch else None) for l in ("eng", *K.LANGS)} if ch else {l: sum(w["chars"][l] for w in j["windows"]) for l in ("eng", *K.LANGS)}
ms = list(V["by_model"]); K.FAM.update({m: SIX.get(m, m) for m in ms}); Dd, X1, X2 = [], [], []
for m in ms:
    S = load(m, "wmt24pp"); Dd.append([delta(S, l) for l in K.LANGS]); t = lambda l, k: S[l, 16][:, k].sum() / chars[l]; X1.append([np.log(t(l, 2) / t("eng", 2)) for l in K.LANGS]); X2.append([np.log(t(l, 0) / t("eng", 0)) for l in K.LANGS])
Dd, X1, X2 = map(np.array, (Dd, X1, X2)); rd = lambda a: [round(float(x), 3) for x in a]
a, loo = K.slope(Dd, [X1, X2], ms); b, _ = K.slope(Dd, [X1, X2], ms, language=True); R["D6 WMT24++"] = dict(models=ms, slope=rd(a[0]), without_each_family=rd(loo), with_language_constants=rd(b[0]))
def one(i): Z = np.stack([X1[i] - X1[i].mean(), X2[i] - X2[i].mean()], 1); return round(float(np.linalg.lstsq(Z, Dd[i, :, 0] - Dd[i, :, 0].mean(), rcond=None)[0][0]), 2)
R["D6 by model"] = {m: one(i) for i, m in enumerate(ms)}; R["core"] = {k: V[k] for k in ("nll", "with_language", "by_model")}
(K.HERE / "b1d6.json").write_text(json.dumps(R, indent=1, ensure_ascii=False)); [print(k, json.dumps(v, ensure_ascii=False)[:900]) for k, v in R.items()]
