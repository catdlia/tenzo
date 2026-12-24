"""Siblings by the loss on the real text: rise of NLL per token after compression (nq - nfp), not KL to the model itself. Description, after the data. -> ../sibnll.json"""
import csv, io, json
import numpy as np
import crit as K
from secondref_io import git_show as g
BIG = "origin/claude/2026-12-23-big:results/2026-12-23_big/"; R = {}; C = K.draws(10000); ci = lambda v: [round(float(x), 5) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]
PAIR = {"4b": ("mamaylm-4b", "bggpt-4b", "ukr", "bul", "origin/claude/2026-12-22-bits:results/2026-12-22_support/data"), "9b": ("mamaylm-9b", "bggpt-9b", "ukr", "bul", BIG + "data_9b"), "7b": ("bielik-7b", "leolm-7b", "pol", "deu", BIG + "data_7b")}
def load(src, m):
    S = {}
    for r in csv.DictReader(io.StringIO(g(f"{src}/{m}.legacy32/windows.csv"))):
        if r["variant"] == "a" and not r["partner"] and r["scheme"] in ("u8", "u16"): S.setdefault((r["corpus"], r["lang"], r["scheme"]), np.full((32, 3), np.nan))[int(r["window"])] = float(r["n"]), float(r["nq"]) - float(r["nfp"]), float(r["nfp"])
    return S
for t, (p, q, lp, lq, src) in PAIR.items():
    A, B = load(src, p), load(src, q)
    for c in ("ntrex", "wmt24pp"):
        for s in ("u16", "u8"):
            if (c, lp, s) not in A: continue
            f = lambda S, l: (C @ S[c, l, s][:, 1]) / (C @ S[c, l, s][:, 0]); u, v = f(B, lp) - f(A, lp), f(A, lq) - f(B, lq); free = [l for l in K.LANGS if l not in (lp, lq)]; d = {l: f(B, l)[0] - f(A, l)[0] for l in free}
            R[f"{t} {c} {s}"] = {"own": [round(float(f(A, lp)[0]), 5), round(float(f(B, lq)[0]), 5)], "sibling": [round(float(f(B, lp)[0]), 5), round(float(f(A, lq)[0]), 5)], lp: ci(u), lq: ci(v), "mean": ci((u + v) / 2), "largest placebo": round(max(abs(d[x] - d[y]) / 2 for x in free for y in free), 5)}
(K.HERE / "sibnll.json").write_text(json.dumps(R, indent=1)); [print(k, json.dumps(v)) for k, v in R.items()]
