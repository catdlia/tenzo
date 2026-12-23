"""F-T16: plans calibrated without Slavic languages, direct. python far.py FIX_RESULTS_DIR model ... -> ../far.json   ln KL of a plan minus ln KL of another, mean of four Slavic languages, bootstrap over windows"""
import csv, json, pathlib, sys
import numpy as np
D = pathlib.Path(sys.argv[1]); LG = ("ukr", "pol", "ces", "bul"); O = {}
for m in sys.argv[2:]:
    for c in ("ntrex", "flores"):
        T = {}
        for l in LG:
            for r in csv.DictReader(open(D / f"data/{m}/far_{c}_{l}.csv")): T.setdefault((l, r["scheme"]), {})[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]))
        w = sorted(T["ukr", "E@5"]); n = len(w); S = [s for l, s in T if l == "ukr"]; B = np.vstack([np.ones(n), np.random.default_rng(0).multinomial(n, np.ones(n) / n, 10000)])
        L = {(l, s): np.log((B @ [T[l, s][i][1] for i in w]) / (B @ [T[l, s][i][0] for i in w])) for l, s in T}; ci = lambda v: [round(float(v[0]), 3), *[round(float(x), 3) for x in np.percentile(v[1:], [2.5, 97.5])]]
        o = O[f"{m} {c}"] = {"windows": n}
        for s in S:
            if s in ("u16", "E@5"): continue
            for ref in [x for x in ("E@5", "Xq@5") if x in S and x != s]: o[f"{s} - {ref}"] = ci(np.mean([L[l, s] - L[l, ref] for l in LG], 0))
(pathlib.Path(__file__).resolve().parent.parent / "far.json").write_text(json.dumps(O, indent=1))
for k, v in O.items(): print("==", k); [print("  ", a, b) for a, b in v.items()]
