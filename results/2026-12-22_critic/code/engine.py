"""L6 recounted from the KL sums printed by the real engine. python engine.py FIX_RESULTS_DIR -> ../engine.json"""
import csv, json, pathlib, sys
import numpy as np
F = pathlib.Path(sys.argv[1]); O = pathlib.Path(__file__).resolve().parent.parent; R = {}
def load(f):
    T, mib, sch = {}, {}, None
    for ln in open(f):
        if ln.startswith("# ref"): mib["f16"] = ln.split("kv_mib=")[1].split()[0]
        elif ln.startswith("#") and "kv_mib" in ln: mib[ln.split()[1]] = float(ln.split("kv_mib=")[1].split()[0])
        elif not ln.startswith(("#", "lang")): l, s, w, n, k = ln.strip().split(",")[:5]; T.setdefault((l, s), {})[int(w)] = (float(k), float(n))
    return T, mib
for f in sorted((F / "engine/kl").glob("*.csv")):
    T, mib = load(f); S = sorted({s for _, s in T}); o = R[f.stem] = dict(kv_mib=mib, schemes=S)
    e = [s for s in S if s.startswith("E")][0]
    for l in sorted({l for l, _ in T}):
        w = sorted(T[l, "q5_0"]); assert all(sorted(T[l, s]) == w and all(T[l, s][i][1] == T[l, "q5_0"][i][1] for i in w) for s in S); n = len(w); B = np.vstack([np.ones(n), np.random.default_rng(0).multinomial(n, np.ones(n) / n, 10000)])
        L = {s: np.log(B @ [T[l, s][i][0] for i in w] / (B @ [T[l, s][i][1] for i in w])) for s in S}; ci = lambda v: [round(float(v[0]), 3), *[round(float(q), 3) for q in np.percentile(v[1:], [2.5, 97.5])]]
        o[l] = dict(windows=[w[0], w[-1], n], KL={s: round(float(np.exp(L[s][0])), 5) for s in S}, plan_minus_q5_0=ci(L[e] - L["q5_0"]), windows_plan_better=sum(T[l, e][i][0] < T[l, "q5_0"][i][0] for i in w))
P = json.load(open(F / "data/eurollm-1.7b/engine_plans.json")); R["eurollm_plan_keys"] = str(P)[:300]
(O / "engine.json").write_text(json.dumps(R, indent=1))
for k, v in R.items(): print("==", k, v if isinstance(v, str) else (v["kv_mib"], *(f"\n  {l}: {x}" for l, x in v.items() if l not in ("kv_mib", "schemes"))))
