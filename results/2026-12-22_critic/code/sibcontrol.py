"""Two reviewers' doubts of round 5 on committed data. (1) sibling effect after subtracting output sensitivity, half log2 of (1 - mean p^2) relative to English; (2) Turkish at 9B: which window. Description, after the data. -> ../sibcontrol.json"""
import csv, io, json
import numpy as np
import crit as K
from secondref_io import git_show as g
PAIR = {"4b": ("mamaylm-4b", "bggpt-4b", "ukr", "bul", "origin/claude/2026-12-22-bits:results/2026-12-22_support/data"), "9b": ("mamaylm-9b", "bggpt-9b", "ukr", "bul", "origin/claude/2026-12-23-big:results/2026-12-23_big/data_9b"), "7b": ("bielik-7b", "leolm-7b", "pol", "deu", "origin/claude/2026-12-23-big:results/2026-12-23_big/data_7b")}
C = K.draws(10000); R = {}; ci = lambda v: [round(float(x), 3) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]
def load(src, m):
    S, P = {}, {}
    for r in csv.DictReader(io.StringIO(g(f"{src}/{m}.legacy32/windows.csv"))):
        if r["variant"] == "a" and not r["partner"] and r["scheme"][0] == "u": S.setdefault((r["corpus"], r["lang"], int(r["scheme"][1:])), np.full((32, 2), np.nan))[int(r["window"])] = float(r["n"]), float(r["kl"])
    for r in csv.DictReader(io.StringIO(g(f"{src}/{m}.legacy32/tokens_summary.csv"))):
        if r["scheme"] == "u16" and r.get("p2_mean"): P[r["corpus"], r["lang"]] = float(r["p2_mean"])
    return S, P
def delta(S, c, l, W=C):
    G = [x for x in K.GRID if (c, l, x) in S]; f = lambda a, x: np.log((W @ S[c, a, x][:, 1]) / (W @ S[c, a, x][:, 0])); return K.crossing(np.log2(G), np.stack([f(l, x) for x in G], -1), f("eng", 16))[0] - 4
for t, (p, q, lp, lq, src) in PAIR.items():
    (A, PA), (B, PB) = load(src, p), load(src, q)
    for c in ("ntrex", "wmt24pp"):
        nz = lambda P, l: .5 * np.log2((1 - P[c, l]) / (1 - P[c, "eng"])); n = {l: nz(PB, l) - nz(PA, l) for l in (lp, lq)}
        U, V = delta(B, c, lp) - delta(A, c, lp), delta(A, c, lq) - delta(B, c, lq)
        R[f"{t} {c}"] = dict(as_is=ci((U + V) / 2), sensitivity_part=round((n[lp] - n[lq]) / 2, 3), after=ci((U + V) / 2 - (n[lp] - n[lq]) / 2), after_first=ci(U - n[lp]), after_second=ci(V + n[lq]))
    if t == "9b":
        W = np.ones((33, 32)); W[np.arange(1, 33), np.arange(32)] = 0; o = {}
        for c in ("ntrex", "wmt24pp"):
            a, b = delta(A, c, "tur", W), delta(B, c, "tur", W); d = b - a; i = int(np.argmax(abs(d[1:] - d[0]))); o[c] = dict(difference=round(d[0], 3), most_influential_window=i, without_it=round(d[i + 1], 3), range_without_one=[round(d[1:].min(), 3), round(d[1:].max(), 3)], ln_kl={m: {L: round(float(np.log(S[c, "tur", L][:, 1].sum() / S[c, "tur", L][:, 0].sum())), 2) for L in K.GRID if (c, "tur", L) in S} for m, S in ((p, A), (q, B))})
        R["turkish 9b"] = o
(K.HERE / "sibcontrol.json").write_text(json.dumps(R, indent=1)); [print(k, json.dumps(v)) for k, v in R.items()]
