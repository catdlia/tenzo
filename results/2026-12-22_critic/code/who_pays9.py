"""Same split for the 9B pair, both units. NTREX. -> ../who_pays9.json"""
import csv, io, json, subprocess
import numpy as np
import crit as K
from secondref_io import git_show as g
BR = "origin/claude/2026-12-23-big"; N = subprocess.run(["git", "ls-tree", "-r", "--full-tree", "--name-only", BR], capture_output=True, text=True, check=True).stdout.split(); C = K.draws(10000); R = {}; ci = lambda v: [round(float(x), 3) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]; L3 = ("eng", "ukr", "bul")
def put(S, l, x, w, n, k): S.setdefault((l, x), np.full((32, 2), np.nan))[int(w)] = float(n), float(k)
def cache(m):
    S = {}
    for r in csv.DictReader(io.StringIO(g(f"{BR}:results/2026-12-23_big/data_9b/{m}.legacy32/windows.csv"))):
        if r["corpus"] == "ntrex" and r["variant"] == "a" and not r["partner"] and r["scheme"][0] == "u" and r["lang"] in L3: put(S, r["lang"], int(r["scheme"][1:]), r["window"], r["n"], r["kl"])
    return S
def weights(m):
    S = {}
    for l in L3:
        p = [f for f in N if f"/{m}.legacy32/ntrexwq_{l}.csv" in f]; assert p, (m, l)
        for r in csv.DictReader(io.StringIO(g(f"{BR}:{p[0]}"))):
            if r["scheme"][0] == "w": put(S, l, int(r["scheme"][1:]), r["window"], r["n"], r["kl_sum"])
    return S
for nm, f in (("cache", cache), ("weights", weights)):
    try: B, P, G = f("gemma-2-9b-it"), f("mamaylm-9b"), f("bggpt-9b")
    except AssertionError as e: print(nm, "missing", e); continue
    lk = lambda S, l, x=16: np.log((C @ S[l, x][:, 1]) / (C @ S[l, x][:, 0])); gr = lambda S, l: [x for x in K.GRID if (l, x) in S]
    for u, d in {"surcharge against English": lambda S, l: K.crossing(np.log2(gr(S, l)), np.stack([lk(S, l, x) for x in gr(S, l)], -1), lk(S, "eng"))[0] - 4, "half log2 KL, no English": lambda S, l: lk(S, l) / (2 * np.log(2))}.items():
        own = (d(B, "ukr") - d(P, "ukr") + d(B, "bul") - d(G, "bul")) / 2; rise = (d(G, "ukr") - d(B, "ukr") + d(P, "bul") - d(B, "bul")) / 2
        R[f"{nm} | {u}"] = dict(own_fall=ci(own), rise_in_sibling=ci(rise), whole=ci(own + rise), share_own=ci(own / (own + rise)), rise_minus_own=ci(rise - own))
(K.HERE / "who_pays9.json").write_text(json.dumps(R, indent=1)); [print(k, json.dumps(v)) for k, v in R.items()]
