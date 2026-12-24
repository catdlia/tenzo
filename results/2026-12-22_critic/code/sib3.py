"""C13: third sibling pair, second count and placebo. python sib3.py 7b|9b|4b [--weights DIR]  -> ../sib3_<pair>[_w].json"""
import csv, io, json, pathlib, sys
import numpy as np
import crit as K
from secondref_io import git_show
PAIR = {"9b": ("mamaylm-9b", "bggpt-9b", "ukr", "bul", "origin/claude/2026-12-23-big:results/2026-12-23_big/data_9b"), "4b": ("mamaylm-4b", "bggpt-4b", "ukr", "bul", "origin/claude/2026-12-22-bits:results/2026-12-22_support/data"), "7b": ("bielik-7b", "leolm-7b", "pol", "deu", "origin/claude/2026-12-23-big:results/2026-12-23_big/data_7b")}
tag = sys.argv[1]; P, Q, LP, LQ, SRC = PAIR[tag]; WD = pathlib.Path(sys.argv[sys.argv.index("--weights") + 1]) if "--weights" in sys.argv else None; AL = ("eng", *K.LANGS); C = K.draws(10000); ci = lambda v: [round(float(x), 3) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]
def load(m, corpus):
    T = {}
    if WD: rows = [(f.stem.split("_")[1], r["scheme"], r["window"], r["n"], r["kl_sum"]) for f in sorted((WD / f"{m}.legacy32").glob("ntrexwq_*.csv")) for r in csv.DictReader(open(f)) if r["scheme"][0] == "w"]
    else: rows = [(r["lang"], r["scheme"], r["window"], r["n"], r["kl"]) for r in csv.DictReader(io.StringIO(git_show(f"{SRC}/{m}.legacy32/windows.csv"))) if r["corpus"] == corpus and r["variant"] == "a" and not r["partner"] and r["scheme"][0] == "u"]
    for l, s, w, n, k in rows: T.setdefault((l, int(s[1:])), np.full((32, 2), np.nan))[int(w)] = float(n), float(k)
    assert all(np.isfinite(v).all() for v in T.values()), m; return T
def bits(T, l, ref="eng"):
    L = [x for x in K.GRID if (l, x) in T]; f = lambda a, x: np.log((C @ T[a, x][:, 1]) / (C @ T[a, x][:, 0])); b, out = K.crossing(np.log2(L), np.stack([f(l, x) for x in L], -1), f(ref, 16)); return b - 4, int(out[0])
R = {}
for co in (("ntrex",) if WD else ("ntrex", "wmt24pp")):
    A, B = load(P, co), load(Q, co); lg = [l for l in K.LANGS if (l, 16) in A and (l, 16) in B]; free = [l for l in lg if l not in (LP, LQ)]; assert all(np.array_equal(A[l, 16][:, 0], B[l, 16][:, 0]) for l in ("eng", *lg)); a, b = {l: bits(A, l) for l in lg}, {l: bits(B, l) for l in lg}
    d = {l: b[l][0] - a[l][0] for l in lg}; U, V = d[LP], -d[LQ]; M = (U + V) / 2; c = np.mean([d[l] for l in free], 0); o = R[co] = {f"{LP} cheaper in {P}": ci(U), f"{LQ} cheaper in {Q}": ci(V), "mean": ci(M)}
    o["verdict"] = "не повторено" if ci(M)[2] < .12 else "повторено" if min(ci(U)[1], ci(V)[1]) > 0 else "невизначено"
    o["surcharge"] = {P: {l: ci(a[l][0]) for l in lg}, Q: {l: ci(b[l][0]) for l in lg}}; o["cells outside the grid"] = sum(x[1] for x in (*a.values(), *b.values())); o["difference in untaught languages"] = {l: ci(d[l]) for l in free}
    o["1 common shift"] = dict(shift=ci(c), first=ci(U - c), second=ci(V + c), shift_does_not_decide=bool(ci(U - c)[1] > 0 and ci(V + c)[1] > 0))
    if len(free) > 1: pl = np.stack([abs(d[x] - d[y]) / 2 for i, x in enumerate(free) for y in free[i + 1:]]); o["2 placebo"] = dict(largest=round(float(pl[:, 0].max()), 3), mean=round(float(pl[:, 0].mean()), 3), above_all=bool(M[0] > pl[:, 0].max()), share_of_bootstrap=round(float((M[1:] > pl[:, 1:].max(0)).mean()), 3))
    for ref in ("ces", "tur"):
        if (ref, 16) in A and ref not in (LP, LQ): o["reference " + ref] = dict(first=ci(bits(B, LP, ref)[0] - bits(A, LP, ref)[0]), second=ci(bits(A, LQ, ref)[0] - bits(B, LQ, ref)[0]))
    f = lambda T, l: np.log(T[l, 16][:, 1].sum() / T[l, 16][:, 0].sum()); o["ln KL per token at 16 levels, second minus first"] = {l: round(float(f(B, l) - f(A, l)), 3) for l in ("eng", *lg)}
(K.HERE / f"sib3_{tag}{'_w' if WD else ''}.json").write_text(json.dumps(R, indent=1, ensure_ascii=False)); [print(co, *(f"\n   {k}: {json.dumps(v, ensure_ascii=False)}" for k, v in o.items())) for co, o in R.items()]
