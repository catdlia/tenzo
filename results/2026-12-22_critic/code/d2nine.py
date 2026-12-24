"""D2 with nine pairs, own count, with and without output sensitivity; and two checks of the third sibling pair. python d2nine.py -> ../d2nine.json (window draws shared; pairs resampled, 10000)"""
import csv, io, json
import numpy as np
import crit as K
from secondref_io import git_show as g
import subprocess, pathlib
B = "origin/claude/2026-12-22-bits"; names = subprocess.run(["git", "-C", str(K.HERE), "ls-tree", "-r", "--full-tree", "--name-only", B], capture_output=True, text=True, check=True).stdout.split()
PAIRS = [r for r in csv.DictReader(io.StringIO(g(f"{B}:results/2026-12-22_support/pairs.csv"))) if r["queue"] != "5"]; CODE = {v: k for k, v in K.CARD.items()}
FAM = dict(zip([p["base"] for p in PAIRS], [{"tinyllama-1.1b": "TinyLlama", "gemma-3-4b-it": "Gemma-3", "gemma-2-2b-it": "Gemma-2", "gemma-2-9b-it": "Gemma-2", "mistral-7b": "Mistral", "llama-3.1-8b": "Llama-3"}[p["base"]] for p in PAIRS])); C = K.draws(10000); AL = ("eng", *K.LANGS)
def folder(m): return next(f[:-12] for d in ("2026-12-22_support", "2026-12-22_bits") for f in names if f.startswith(f"results/{d}/data/{m}.") and f.endswith("/windows.csv") and ".rot" not in f)
S, P2 = {}, {}
for m in {x for p in PAIRS for x in (p["base"], p["adapted"])}:
    d = folder(m)
    for r in csv.DictReader(io.StringIO(g(f"{B}:{d}/windows.csv"))):
        if r["variant"] == "a" and not r["partner"] and r["scheme"][0] == "u": S.setdefault((m, r["corpus"], r["lang"], int(r["scheme"][1:])), np.full((32, 2), np.nan))[int(r["window"])] = float(r["n"]), float(r["kl"])
    for r in csv.DictReader(io.StringIO(g(f"{B}:{d}/tokens_summary.csv"))):
        if r["scheme"] == "u16" and r.get("p2_mean"): P2[m, r["corpus"], r["lang"]] = float(r["p2_mean"])
lk = lambda m, c, l, L=16: np.log((C @ S[m, c, l, L][:, 1]) / (C @ S[m, c, l, L][:, 0]))
def delta(m, c, l): G = [x for x in K.GRID if (m, c, l, x) in S]; return np.clip(K.crossing(np.log2(G), np.stack([lk(m, c, l, x) for x in G], -1), lk(m, c, "eng"))[0] - 4, -1, 2)
noise = lambda m, c, l: .5 * np.log2((1 - P2[m, c, l]) / (1 - P2[m, c, "eng"])); r3 = lambda v: [round(float(x), 3) for x in v]; R = {}
for c in ("ntrex", "wmt24pp"):
    ps = [p for p in PAIRS if all((x, c, l, 16) in S for x in (p["base"], p["adapted"]) for l in AL)]; o = R[c] = {}
    for nm, sub in (("D2", 0), ("D2 minus output sensitivity", 1)):
        fall, did = [], []
        for p in ps:
            t = CODE[p["lang"]]; skip = {t, *(CODE[x] for x in p["other_languages_also_taught"].split())}; h = lambda l: delta(p["base"], c, l) - delta(p["adapted"], c, l) - sub * (noise(p["base"], c, l) - noise(p["adapted"], c, l)); f = h(t); fall.append(f); did.append(f - np.mean([h(l) for l in K.LANGS if l not in skip], 0))
        F, D = np.stack(fall), np.stack(did); ix = np.random.default_rng(5).integers(0, len(ps), (C.shape[0] - 1, len(ps)))
        def q(V, keep=None):
            V = V if keep is None else V[keep]; i = ix % len(V) if len(V) == len(ps) else np.random.default_rng(6).integers(0, len(V), (C.shape[0] - 1, len(V))); b = V[:, 1:].T[np.arange(len(i))[:, None], i].mean(1); return r3((V[:, 0].mean(), *np.percentile(b, [2.5, 97.5])))
        fam = sorted({FAM[p["base"]] for p in ps}); fm = np.stack([D[[i for i, p in enumerate(ps) if FAM[p["base"]] == f]].mean(0) for f in fam]); j = np.random.default_rng(7).integers(0, len(fam), (10000, len(fam))); fb = fm[:, 1:].T[np.arange(10000)[:, None], j].mean(1)
        a, b = q(D), q(F); o[nm] = dict(pairs=len(ps), difference_of_differences=a, fall=b, share_positive=float((D[:, 0] > 0).mean()), verdict="підтверджено" if a[1] > 0 and b[1] > 0 and (D[:, 0] > 0).mean() >= .75 else "невизначено", over_base_families=r3((fm[:, 0].mean(), *np.percentile(fb, [2.5, 97.5]))), one_value_per_pair={p["adapted"]: r3((D[i, 0], F[i, 0])) for i, p in enumerate(ps)}, without_new_pairs=q(D, [i for i, p in enumerate(ps) if p["base"] != "mistral-7b"]), fall_without_new_pairs=q(F, [i for i, p in enumerate(ps) if p["base"] != "mistral-7b"]))
    ci = lambda v: r3((v[0], *np.percentile(v[1:], [2.5, 97.5]))); d = {l: delta("leolm-7b", c, l) - delta("bielik-7b", c, l) for l in K.LANGS}
    o["German beyond Ukrainian, which neither was taught: (UK gap) - (DE gap)"] = ci(d["ukr"] - d["deu"]); o["Polish beyond Turkish"] = ci(d["pol"] - d["tur"])
    o["ln KL over the base, own model"] = {m: {l: ci(lk(m, c, l) - lk("mistral-7b", c, l)) for l in AL} for m in ("bielik-7b", "leolm-7b")}
(K.HERE / "d2nine.json").write_text(json.dumps(R, indent=1, ensure_ascii=False)); [print(c, *(f"\n   {k}: {json.dumps(v, ensure_ascii=False)}" for k, v in o.items())) for c, o in R.items()]
