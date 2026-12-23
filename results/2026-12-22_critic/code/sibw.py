"""Siblings under quantized weights (rules c387046 for 4B, c4098da for 9B), second count. python sibw.py WQ_DIR 4b|9b -> ../sibw_<size>.json ; --selftest: the cache sums of the 4B pair instead (known: 0.245)"""
import csv, json, pathlib, sys
import numpy as np
import crit as K
D, size = pathlib.Path(sys.argv[1]), sys.argv[2]; C = K.draws(10000); own = {"mamaylm": "ukr", "bggpt": "bul"}
def read(m):
    t = {}
    if "--selftest" in sys.argv: rows = [(r["lang"], r["scheme"], r["window"], r["n"], r["kl"]) for r in csv.DictReader(open(D / f"{m}.legacy32/windows.csv")) if r["corpus"] == "ntrex" and r["variant"] == "a" and not r["partner"] and r["scheme"][0] == "u"]
    else: rows = [(f.stem.split("_")[1], r["scheme"], r["window"], r["n"], r["kl_sum"]) for f in sorted(next(D.glob(m + ".*")).glob("ntrexwq_*.csv")) for r in csv.DictReader(open(f)) if r["scheme"][0] == "w"]
    for l, s, w, n, k in rows: t.setdefault((l, int(s[1:])), {})[int(w)] = (float(n), float(k))
    for k, v in t.items(): assert sorted(v) == list(range(32)) and np.isfinite(list(v.values())).all(), (m, k)
    return {k: np.array([v[i] for i in range(32)]) for k, v in t.items()}
T = {m: read(f"{m}-{size}") for m in own}; f = lambda T, l, L: np.log((C @ T[l, L][:, 1]) / (C @ T[l, L][:, 0])); miss = [(m, l) for m in own for l in ("eng", "ukr", "bul") if (l, 16) not in T[m]]
if miss: print("missing", miss, "- no verdict"); sys.exit()
for l in ("eng", "ukr", "bul"): assert np.array_equal(T["mamaylm"][l, 16][:, 0], T["bggpt"][l, 16][:, 0]), "windows differ"
mono = all((np.diff([float(f(T[m], l, L)[0]) for L in K.GRID]) < 0).all() for m in own for l in ("eng", "ukr", "bul"))
def sur(m, l): y = np.stack([f(T[m], l, L) for L in K.GRID], -1); return np.clip(K.crossing(np.log2(K.GRID), y, f(T[m], "eng", 16))[0] - 4, -1, 2)
d = {"ukr": sur("bggpt", "ukr") - sur("mamaylm", "ukr"), "bul": sur("mamaylm", "bul") - sur("bggpt", "bul")}; d["mean"] = (d["ukr"] + d["bul"]) / 2; ci = lambda v: [round(float(x), 3) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]
o = {k: ci(v) for k, v in d.items()}; o["surcharge"] = {m: {l: ci(sur(m, l)) for l in ("ukr", "bul")} for m in own}; o["KL falls with every level"] = mono
o["verdict"] = "не повторено" if o["mean"][2] < .12 else "повторено" if o["ukr"][1] > 0 and o["bul"][1] > 0 else "невизначено"
if "--selftest" not in sys.argv: (K.HERE / f"sibw_{size}.json").write_text(json.dumps(o, indent=1, ensure_ascii=False))
print(json.dumps(o, ensure_ascii=False))
