"""Audit of the eight-page plan: every cell of the 4B and 9B weight rows of table 1, from the raw window sums. -> ../audit8c.json"""
import csv, io, json, itertools
import numpy as np
import crit as K
from secondref_io import git_show as g
W = np.ones((1, 32)); R = {}; Z = {}
def sur(m, l):
    for x in ("eng", l):
        if (m, x) not in Z:
            o = Z[m, x] = {}
            for r in csv.DictReader(io.StringIO(g(f"origin/claude/2026-12-22-bits:results/2026-12-22_support/wq_siblings/{m}.legacy32/ntrexwq_{x}.csv"))):
                if r["scheme"][0] == "w": o.setdefault(int(r["scheme"][1:]), np.full((32, 2), np.nan))[int(r["window"])] = float(r["n"]), float(r["kl_sum"])
    s, e = Z[m, l], Z[m, "eng"]; G = sorted(s); f = lambda a, L: np.log(a[L][:, 1].sum() / a[L][:, 0].sum()); return K.crossing(np.log2(G), np.array([[f(s, L) for L in G]]), np.array([f(e, 16)]))[0][0] - 4
for z, ls in (("4b", ("deu", "ces", "pol", "bul", "ukr", "tur", "ell")), ("9b", ("pol", "bul", "ukr"))):
    d = {l: sur("bggpt-" + z, l) - sur("mamaylm-" + z, l) for l in ls}; u = [l for l in ls if l not in ("bul", "ukr")]
    R[z] = dict(cells={l: round(float(v), 3) for l, v in d.items()}, effect=round(float((d["ukr"] - d["bul"]) / 2), 3), placebo=round(float(max((abs(d[a] - d[b]) / 2 for a, b in itertools.combinations(u, 2)), default=np.nan)), 3))
(K.HERE / "audit8c.json").write_text(json.dumps(R, indent=1)); print(json.dumps(R))
