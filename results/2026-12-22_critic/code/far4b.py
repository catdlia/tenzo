"""F-T16, beside far4.py: plans rebuilt from sensitivities, noise of a repeated run, F-T15 with EuroLLM. PYTHONPATH=<fix>/scripts:<fix>/python python far4b.py FIX_ROOT AGY_ROOT -> ../far4b.json"""
import json, pathlib, sys
import numpy as np
import kv_alloc_plans as P
import far4 as Z
fix, agy = (pathlib.Path(x) for x in sys.argv[1:3]); R = {"plans rebuilt": {}, "Xq - E: far run, mix run (same plans, same windows)": {}}; L8 = ("eng", "ukr", "pol", "ces", "bul", "deu", "tur", "ell")
for m in Z.MS:
    eq = {}
    for l in L8:
        f = next(q for q in (fix / f"results/2026-12-22_fix/data/{m}/sens_ntrex_{l}.csv", agy / f"results/2026-12-24_agy/ft16/{m}/sens_ntrex_{l}.csv") if q.exists()); eq[l] = P.load(f, eq=True)
    J = json.loads(Z.g(f"{Z.MS[m]}{m}/far.json")); N = json.loads(json.dumps(P.build_far(eq))); R["plans rebuilt"][m] = N == J
src = lambda m: Z.A if m == "eurollm-1.7b" else Z.F
FIVE = ("eurollm-1.7b", "gemma-2-2b-it", "granite-3.3-2b", "llama-3.2-1b", "qwen3-1.7b", "salamandra-2b")
for c in ("ntrex", "flores"):
    M = {m: {l: Z.read(f"{src(m)}{m}/mix_{c}_{l}.csv") for l in Z.LG} for m in FIVE}; d = lambda S, p, q: float(np.mean([np.log(S[l][f"{p}@5"][:, 1].sum() / S[l][f"{q}@5"][:, 1].sum()) for l in Z.LG]))
    R["Xq - E: far run, mix run (same plans, same windows)"][c] = {m: [Z.R[c]["Xq - E"]["models"][m][0], round(d(M[m], "Xq", "E"), 3)] for m in Z.MS}
    R["F-T15 " + c] = {"all six files": {f"{p} - {q}": Z.t([d(M[m], p, q) for m in FIVE]) if 5 in Z.T975 else None for p, q in (("Nq", "E"), ("Nq", "Xq"))}, "without granite": {f"{p} - {q}": Z.t([d(M[m], p, q) for m in FIVE if m[:4] != "gran"]) for p, q in (("Nq", "E"), ("Nq", "Xq"))}, "without EuroLLM": {f"{p} - {q}": Z.t([d(M[m], p, q) for m in FIVE if m[:4] != "euro"]) for p, q in (("Nq", "E"), ("Nq", "Xq"))}}
(Z.K.HERE / "far4b.json").write_text(json.dumps(R, indent=1)); print("#### B"); print(json.dumps(R, indent=1))
