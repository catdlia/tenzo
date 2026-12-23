"""C6: six models together, and the simple baseline K0. python cure_six.py DIR_WITH_MODELS -> ../cure_six.json   (reads ../cure_<model>.json, simple_*, first_*/test_*)"""
import csv, json, pathlib, sys
import numpy as np
from scipy.stats import t
D = pathlib.Path(sys.argv[1]); O = pathlib.Path(__file__).parent.parent; MS = ["llama-3.2-1b", "qwen3-1.7b", "salamandra-2b", "eurollm-1.7b", "gemma-2-2b-it", "granite-3.3-2b"]; SL = ["ukr", "pol", "ces", "bul"]
LV = [2, 4, 8, 16, 32, 64, 256]; BIT = np.array([2, 3, 4, 5, 6, 7, 9]); R = {}
def load(f):
    d = {}
    for z in csv.DictReader(open(f)): d.setdefault(z["scheme"], {})[int(z["window"])] = [float(z["kl_sum"]), float(z["n"])]
    return d
def G(lk, c):
    c = np.minimum.accumulate(c, 1); i = np.clip((c > lk[:, None]).sum(1) - 1, 0, 5); r = np.arange(len(lk)); return BIT[i] + (lk - c[r, i]) / (c[r, i + 1] - c[r, i]) * (BIT[i + 1] - BIT[i]) - 5
ci = lambda v: [round(float(v[0]), 3), *[round(float(x), 3) for x in np.percentile(v[1:], [2.5, 97.5])]]
def ti(v): v = np.array(v); h = t.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5; return dict(values=np.round(v, 3).tolist(), median=round(float(np.median(v)), 3), mean=round(float(v.mean()), 3), t95=[round(float(v.mean() + s * h), 3) for s in (-1, 1)])
for co in ("ntrex", "flores"):
    J = {m: json.load(open(O / f"cure_{m}.json")) for m in MS if (O / f"cure_{m}.json").exists()}; J = {m: j[co] for m, j in J.items() if co in j}; r = R[co] = dict(models=list(J))
    for k in ("premium", "G_E", "G_X", "E-split", "E-premium", "E-R", "X-E", "half_dlnKL", "half_dG", "half_E-0.8X"): r[k] = {"slav4": ti([j[k]["slav4"][0] for j in J.values()]), **{l: ti([j[k][l][0] for j in J.values()]) for l in ("ukr", "pol", "ces", "bul")}}
    for k in ("ratio_full", "ratio_half"): r[k] = {l: dict(values=[round(j[k][l][0], 3) for j in J.values()], median=round(float(np.median([j[k][l][0] for j in J.values()])), 3)) for l in SL}
    r["K0"] = {}
    for m in MS:
        if not (D / m / f"simple_{co}_eng.csv").exists(): continue
        P = json.load(open(D / m / "simple.json"))["*"]; b = {s: float(np.mean([BIT[LV.index(x)] for x in P[s]["K"] + P[s]["V"]])) for s in ("splitE@5", "E@5", "K0@5")}; assert max(b.values()) <= 5, (m, b)
        g = {}
        for l in ["eng", *SL]:
            S = load(D / m / f"simple_{co}_{l}.csv"); F = load(next(D.glob(f"{m}/first_{co}_{l}.csv"), D / m / f"test_{co}_{l}.csv")); w = sorted(S["E@5"]); n = len(w); W = np.vstack([np.ones(n), np.random.default_rng(0).multinomial(n, np.ones(n) / n, 4000)])
            L = lambda T, s: np.log(W @ [T[s][x][0] for x in w] / (W @ [T[s][x][1] for x in w])); same = float(np.abs(L(S, "E@5") - L(F, "E@5")).max()); c = np.stack([L(F, f"u{x}") for x in LV], 1); g[l] = {s: G(L(S, s), c) for s in b}; g[l]["rerun"] = same
        av = lambda s: np.mean([g[l][s] for l in SL], 0); q = {"split": av("splitE@5"), "K0": av("K0@5"), "E": av("E@5")}
        r["K0"][m] = dict(bits=b, slav4={k: ci(v) for k, v in q.items()}, E_minus_K0=ci(q["E"] - q["K0"]), K0_minus_split=ci(q["K0"] - q["split"]), share_of_gain_over_split=round(float((q["K0"] - q["split"])[0] / (q["E"] - q["split"])[0]), 2), eng_E_minus_K0=ci(g["eng"]["E@5"] - g["eng"]["K0@5"]), rerun_max_dln=round(max(x["rerun"] for x in g.values()), 5))
(O / "cure_six.json").write_text(json.dumps(R, indent=1))
for co, r in R.items():
    print("==", co, r["models"])
    for k, v in r.items():
        if k == "K0": [print("  K0", m, json.dumps(x)) for m, x in v.items()]
        elif k != "models": print(" ", k, json.dumps(v.get("slav4", {})), {l: v[l]["median"] for l in SL}, v["ukr"]["values"])
