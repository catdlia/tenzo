#!/usr/bin/env python3
"""Own recount of the needle part of the long study (L3, L4), from scores.csv only; long_needle_analyze.py and core's needle.json not opened before.
Rules: results/2026-12-22_long/PLAN.md section 2 (L3), L4 as in L-A6 (section 13: points, logits of MK and MV apart, retained share), note of 24.12 07:20.
Main measure 1/2 MK + 1/2 MV accuracy (official evaluator); Gemma-3-4B MK only. Bootstrap 10000 over context number, default_rng(0), shared by all languages and models.
    python3 scripts/recount_needle_l34.py > results/paper/recount_needle_l34.txt"""
import csv, io, sys, numpy as np
from recount_bits import git
EV = sys.argv[sys.argv.index("--eval") + 1] if "--eval" in sys.argv else None
SRC = {"Llama-3.1-8B": [("56285dfa", "results/2026-12-22_long/data/cure_llama-3.1-8b/scores.csv")],
       "Qwen2.5-7B": [("56285dfa", "results/2026-12-22_long/data/needle_qwen2.5-7b/scores.csv")],
       "Gemma-3-4B": [("f523d22c", f"results/2026-12-22_support/needle/data/needle_gemma-3-4b/lane{k}/scores.csv") for k in (0, 1)]}
MKONLY = {"Gemma-3-4B"}; LANGS = ("en", "pl", "uk", "cs"); SL = LANGS[1:]; NC = 100
rng = np.random.default_rng(0); ix = np.vstack([np.arange(NC), rng.integers(0, NC, (10000, NC))])
ci = lambda v: np.percentile(v[1:], [2.5, 97.5]); f = lambda v, s=100, d=1: f"{s * v[0]:+.{d}f} [{s * ci(v)[0]:+.{d}f}, {s * ci(v)[1]:+.{d}f}]"
lg = lambda x: np.log((x + .005) / (1.005 - x))
def load(m, ev):
    S, N = {}, {}
    for ref, p in SRC[m]:
        for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{p}"))):
            c = r["run"].split("_", 1)[1]
            if c not in ("f16", "q4_0") or r["type"] not in ("mk", "mv"): continue
            k = (r["lang"], c, r["type"]); S.setdefault(k, np.zeros(NC)); N.setdefault(k, np.zeros(NC)); S[k][int(r["context"])] += float(r[ev]); N[k][int(r["context"])] += 1
    assert all((n == (4 if k[2] == "mk" else 1)).all() for k, n in N.items()) and len(S) == 16, m
    return {k: S[k][ix].sum(1) / N[k][ix].sum(1) for k in S}  # (draws,) accuracy per language, condition, type
def per_model(A, mkonly):
    main = lambda l, c: A[l, c, "mk"] if mkonly else (A[l, c, "mk"] + A[l, c, "mv"]) / 2
    logit = lambda l, c: lg(A[l, c, "mk"]) if mkonly else (lg(A[l, c, "mk"]) + lg(A[l, c, "mv"])) / 2
    drop = {l: main(l, "f16") - main(l, "q4_0") for l in LANGS}; ldrop = {l: logit(l, "f16") - logit(l, "q4_0") for l in LANGS}
    keep = {l: main(l, "q4_0") / main(l, "f16") for l in LANGS}
    return dict(delta=-np.mean([drop[l] for l in LANGS], 0), gp=np.mean([drop[l] for l in SL], 0) - drop["en"],
                gl=np.mean([ldrop[l] for l in SL], 0) - ldrop["en"], gs=keep["en"] - np.mean([keep[l] for l in SL], 0),
                keep=np.mean([keep[l] for l in LANGS], 0), f16={l: main(l, "f16")[0] for l in LANGS}, q4={l: main(l, "q4_0")[0] for l in LANGS})
def L3(d): lo, hi = ci(d); return "confirmed" if hi < 0 and d[0] <= -.02 else "decrease less than 2 pp" if lo > -.02 else "undetermined"
def L4(gp, gl, gs, keep):
    if keep[0] < .25: return "not judged, floor"
    pc, pl = ci(gp)[0] > 0 and gp[0] >= .02, ci(gp)[1] < .02
    if pc and ci(gl)[0] > 0 and ci(gs)[0] > 0: return "confirmed"
    if pl and ci(gs)[1] < .025: return "difference less than 2 pp"
    return "depends on scale" if pc or pl else "undetermined"
def run(ev):
    R = {m: per_model(load(m, ev), m in MKONLY) for m in SRC}
    print(f"===== evaluator: {ev}")
    for m, r in R.items():
        print(f"  {m}{' (MK only)' if m in MKONLY else ''}: f16 " + " ".join(f"{l} {100 * r['f16'][l]:.1f}" for l in LANGS) + " | q4_0 " + " ".join(f"{l} {100 * r['q4'][l]:.1f}" for l in LANGS))
        print(f"    delta {f(r['delta'])} pp -> L3 {L3(r['delta'])} | Gamma points {f(r['gp'])}, logits {f(r["gl"], 1, 2)}, share {f(r["gs"], 1, 3)}; retained {r['keep'][0]:.3f}{' FLOOR, not informative about languages' if r['keep'][0] < .25 else ''}")
    out = {}
    for name, ms in (("all three", list(R)), ("without Qwen2.5-7B", [m for m in R if m != "Qwen2.5-7B"]), ("models not on the floor (description)", [m for m in R if R[m]["keep"][0] >= .25])):
        g = {k: np.mean([R[m][k] for m in ms], 0) for k in ("delta", "gp", "gl", "gs", "keep")}
        v3, v4 = L3(g["delta"]), L4(g["gp"], g["gl"], g["gs"], g["keep"]); out[name] = (v3, v4)
        print(f"  {name} ({', '.join(ms)}): delta {f(g['delta'])} pp -> L3 {v3}; Gamma points {f(g['gp'])}, logits {f(g["gl"], 1, 2)}, share {f(g["gs"], 1, 3)}; retained {g['keep'][0]:.3f} -> L4 {v4}")
    return out
o = run("official"); t = run("in_tags_joined")
for k in o: print(f"evaluators {k}: {'same' if o[k] == t[k] else 'DIFFER: official ' + str(o[k]) + ' / in_tags ' + str(t[k])}")
