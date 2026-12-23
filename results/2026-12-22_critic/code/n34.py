"""C7, forecast for N3 and N4: does noise inside the network order the languages like the cache? python n34.py DIR_OF_NOISE(<model>/ntrex_<lang>.csv) DA6_DIR -> ../n34.json"""
import csv, json, pathlib, sys
import numpy as np
NO = pathlib.Path(sys.argv[1]); HERE = pathlib.Path(__file__).resolve().parent; sys.argv = ["da6.py", sys.argv[2]]
exec((HERE / "da6.py").read_text().split("cen = lambda")[0].replace("pathlib.Path(__file__)", "HERE / pathlib.Path('da6.py')"))   # tables, draws, Y[cache|weights|iso]
OUT = {}; YN = {}
for d in sorted(NO.iterdir()):
    m = d.name
    if m not in MS or len(list(d.glob("ntrex_*.csv"))) < 8: continue
    t = {l: {k: np.array([float(r[k]) for r in csv.DictReader(open(d / f"ntrex_{l}.csv"))]) for k in ("n", "lp_fp", "n2_rel", *(f"n{a}_{j}" for a in "34" for j in range(4))) if k in next(csv.DictReader(open(d / f"ntrex_{l}.csv")))} for l in ("eng", *LG)}
    meta = json.load(open(d / "meta.json")); assert all(np.array_equal(t[l]["n"], c[m][l, "u16"]["n"]) for l in LG)
    q = lambda l, k: np.log((C @ t[l][k]) / (C @ t[l]["n"])); YN[m] = {k: np.stack([q(l, k) - q("eng", k) for l in LG]) for k in t["eng"] if k[:2] in ("n3", "n4")}
    i = MS.index(m); r = lambda a, b: [round(float(np.corrcoef(a[:, 0], b[:, 0])[0, 1]), 2)] + [round(float(v), 2) for v in np.percentile([np.corrcoef(a[:, j], b[:, j])[0, 1] for j in range(1, 1500)], [2.5, 97.5])]
    kl = {k: float(np.exp(q("eng", k)[0]) / meta["kl16_eng"]) for k in ("n3_2", "n4_2")}
    OUT[m] = dict(f_N4=round(meta["strengths"]["kv"][2], 3), eng_KL_vs_cache=kl, **{f"r_{a}_{b}": r(x, Y[b][i]) for a, x in (("N3", YN[m]["n3_2"]), ("N4", YN[m]["n4_2"]), ("iso", Y["iso"][i])) for b in ("cache", "weights")}, r_weights_cache=r(Y["weights"][i], Y["cache"][i]), r_N3_N4=r(YN[m]["n3_2"], YN[m]["n4_2"]),
        y={k: np.round(v[:, 0], 2).tolist() for k, v in (("cache", Y["cache"][i]), ("weights", Y["weights"][i]), ("N4", YN[m]["n4_2"]), ("N3", YN[m]["n3_2"]), ("iso", Y["iso"][i]))}, r_N4_strengths={j: r(YN[m][f"n4_{j}"], Y["cache"][i])[0] for j in range(4)}, r_N3_strengths={j: r(YN[m][f"n3_{j}"], Y["cache"][i])[0] for j in range(4)})
OUT["languages"] = list(LG); (HERE.parent / "n34.json").write_text(json.dumps(OUT, indent=1))
for m, o in OUT.items(): print(m, json.dumps(o) if m == "languages" else "\n  " + "\n  ".join(f"{k} {json.dumps(v)}" for k, v in o.items()))
