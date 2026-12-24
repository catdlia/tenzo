"""F-T16 with four models (agy 671a6045): second count, input checks. -> ../far4.json"""
import csv, io, json, subprocess
import numpy as np
import crit as K
from secondref_io import git_show as g
A, F = "671a6045:results/2026-12-24_agy/ft16/", "a30f96b0:results/2026-12-22_fix/data/"
MS = {"eurollm-1.7b": A, "llama-3.2-1b": F, "qwen3-1.7b": F, "salamandra-2b": A}; LG = ("ukr", "pol", "ces", "bul"); R = {"checks": {}}; T975 = {2: 4.30265, 3: 3.18245, 4: 2.77645, 5: 2.57058}
def read(p):
    o = {}
    for r in csv.DictReader(io.StringIO(g(p))): o.setdefault(r["scheme"], {})[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]))
    return {s: np.array([v[i] for i in sorted(v)]) for s, v in o.items()}
def t(v): v = np.array(v); h = T975[len(v) - 1] * v.std(ddof=1) / len(v) ** .5; return [round(float(x), 4) for x in (v.mean(), v.mean() - h, v.mean() + h)]
def bits(p): return float(np.mean(np.log2(p["K"] + p["V"])))
for c in ("ntrex", "flores"):
    D = {m: {l: read(f"{d}{m}/far_{c}_{l}.csv") for l in LG} for m, d in MS.items()}; o = R[c] = {}
    for m in MS:
        S = D[m]; n = {l: len(S[l]["E@5"]) for l in LG}; ch = R["checks"][f"{m} {c}"] = dict(windows=sorted(set(n.values())), same_schemes=len({tuple(sorted(x)) for x in S.values()}) == 1, same_tokens=all(np.array_equal(v[:, 0], S[l]["u16"][:, 0]) for l in LG for v in S[l].values()), finite_positive=all(np.isfinite(v).all() and (v[:, 1] > 0).all() for l in LG for v in S[l].values()))
        try:
            src = A if m == "eurollm-1.7b" else F; M = {l: read(f"{src}{m}/mix_{c}_{l}.csv") for l in LG}; ch["same scheme in the mix run, max relative difference"] = {s: float(max(np.max(abs(M[l][s][:, 1] / S[l][s][:, 1] - 1)) for l in LG)) for s in ("u16", "E@5", "Xq@5") if s in M["ukr"] and s in S["ukr"]}
        except (subprocess.CalledProcessError, KeyError) as e: ch["mix"] = str(e)[:80]
    for p, q in [(x, y) for y in ("E", "Xq") for x in ("W4", "W3", "Ld", "Lt", "Le")] + [("Xq", "E")]:
        pt, cells = [], {}
        for m in MS:
            n = len(D[m]["ukr"]["u16"]); C = K.draws(10000, n); v = np.mean([np.log((C @ D[m][l][f"{p}@5"][:, 1]) / (C @ D[m][l][f"{q}@5"][:, 1])) for l in LG], 0); pt.append(v[0]); cells[m] = [round(float(x), 3) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]
        o[f"{p} - {q}"] = dict(t=t(pt), without_each={m: t([x for j, x in enumerate(pt) if j != i])[0] for i, m in enumerate(MS)}, models=cells)
pl = R["plans"] = {}
for m, d in MS.items():
    J = json.loads(g(f"{d}{m}/far.json")); fx = json.loads(g(f"{F}{m}/far.json")) if m != "salamandra-2b" else None; al = {**{k: v for k, v in J["*"].items()}, **{f"{l} {k}": v for l in LG for k, v in J[l].items()}}
    E = J["*"]["E@5"]; pl[m] = dict(equal_to_committed=None if fx is None else fx == J, mean_bits={k: round(bits(v), 3) for k, v in al.items()}, W4_cells_different_from_E=sum(a != b for s in "KV" for a, b in zip(J["*"]["W4@5"][s], E[s])), cells=2 * len(E["K"]))
(K.HERE / "far4.json").write_text(json.dumps(R, indent=1))
for c in ("ntrex", "flores"): print("==", c); [print("  ", k, v["t"], "without each", v["without_each"], *v["models"].values()) for k, v in R[c].items()]
for k in ("checks", "plans"): print("==", k); [print("  ", a, json.dumps(b)) for a, b in R[k].items()]
