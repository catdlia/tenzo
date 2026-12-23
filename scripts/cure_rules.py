#!/usr/bin/env python3
"""Conditions L2-L5 of paper/CRITERION_PROPOSAL.md from the sums of KL per window in the fix branch (own G; the G tables of fix are only a check), budget 5 = uniform 16 levels.
Readings of the points the text left open were fixed after the first model (Llama-3.2-1B) and before the others; the stricter one decides. Usage: cure_rules.py [ref]"""
import csv, io, sys
import numpy as np
from recount_bits import git
FAM = {"eurollm": "EuroLLM", "qwen3": "Qwen3", "llama-3": "Llama-3", "salamandra": "Salamandra", "gemma-2": "Gemma-2", "granite": "Granite", "olmo-2": "OLMo-2"}
ref = sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-22-fix"; C = sys.argv[2] if len(sys.argv) > 2 else "ntrex"; WIN = range(16, 32) if C == "ntrex" else range(32);   # the rules use ntrex; flores is beside
G, P, W = {}, {}, {}
D = "results/2026-12-22_fix"; names = git("ls-tree", "-r", "--name-only", ref, D).split(); BITS = {"u2": 2, "u4": 3, "u8": 4, "u16": 5, "u32": 6, "u64": 7, "u256": 9}
for f in names:   # sums of KL per window -> W[model, lang][scheme] = {window: (kl, n)}
    q = f.split("/")
    if len(q) == 5 and q[2] == "data" and (q[4].startswith(f"test_{C}_") or q[4].startswith(f"first_{C}_") and f.replace("/first_", "/test_") not in names):   # first_*: first stage of fix, same plans and windows
        for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{f}"))):
            if int(r["window"]) in WIN: W.setdefault((q[3], r["lang"]), {}).setdefault(r["scheme"], {})[int(r["window"])] = (float(r["kl_sum"]), int(r["n"]))
def lk(m, l, s, idx):   # ln KL per token on the windows idx
    v = np.array([W[m, l][s][w] for w in idx]); return np.log(v[:, 0].sum() / v[:, 1].sum())
def bits(m, l, y, idx):   # point of the uniform curve with this ln KL, minus 5
    c = [lk(m, l, u, idx) for u in BITS]; return np.interp(-y, [-v for v in c], list(BITS.values())) - 5
for (m, l), sch in W.items():
    if (m, "eng") not in W: continue
    P[m, l] = bits(m, l, lk(m, "eng", "u16", WIN), WIN)
    for k in sch:
        if k.endswith("@5"): G[m, l, k[:-2]] = bits(m, l, lk(m, l, k, WIN), WIN)
for f in names:   # tables of fix: only a check of my G
    if f.rsplit("/", 1)[-1].startswith("G") and f.endswith(f"_{C}.csv"):
        d = [max(abs(G[r["model"], r["lang"], r["plan"]] - float(r["G_bits"])), abs(P[r["model"], r["lang"]] - float(r["premium_bits"]))) for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{f}"))) if r["budget"] == "5" and (r["model"], r["lang"], r["plan"]) in G]
        print("check", f.rsplit("/", 1)[-1], len(d), "values, largest difference", round(max(d), 5) if d else None)
SL = ("ukr", "pol", "ces", "bul"); ALL = (*SL, "deu", "tur", "ell"); ms = sorted({k[0] for k in G}); fam = [next(v for k, v in FAM.items() if m.startswith(k)) for m in ms]; U = sorted(set(fam)); rng = np.random.default_rng(0)
full = lambda m, S: (m, "eng", "E") in G and all((m, l, p) in G for l in S for p in ("E", "X", "split", "R0", "R1", "R2")); bad = [m for m in ms if not full(m, SL)]
if bad: print("left out, incomplete:", bad); ms = [m for m in ms if m not in bad]; fam = [next(v for k, v in FAM.items() if m.startswith(k)) for m in ms]; U = sorted(set(fam))
seven = all(full(m, ALL) for m in ms)   # the first stage of fix has four languages only: then the seven are not judged
AVG = ALL if seven else SL
def ci(f):   # f(model) -> value; mean over families, bootstrap over families
    v = np.array([np.mean([f(m) for m, g in zip(ms, fam) if g == u]) for u in U]); lo, hi = np.percentile(v[rng.integers(0, len(U), (10000, len(U)))].mean(1), [2.5, 97.5]) if len(U) > 1 else (np.nan, np.nan); return v.mean(), lo, hi
print("fix", git("rev-parse", "--short", ref).strip(), len(ms), "models", len(U), "families:", *ms); ok = {}
rnd = lambda m, l: np.mean([G[m, l, f"R{i}"] for i in range(3)]); L2 = []
for n, S in (("four Slavic", SL), *([("seven", ALL)] if seven else [])):
    for t, f in (("G of the English plan", lambda m: np.mean([G[m, l, "E"] for l in S])), ("  minus split", lambda m: np.mean([G[m, l, "E"] - G[m, l, "split"] for l in S])), ("  minus random", lambda m: np.mean([G[m, l, "E"] - rnd(m, l) for l in S]))):
        a, lo, hi = ci(f); L2.append(lo > 0); print(f"L2 {n:12s} {t:24s} mean of families {a:+.3f} " + (f"lowest / highest family {lo:+.3f} / {hi:+.3f}, not an interval; do not print in the paper" if len(U) < 4 else f"[{lo:+.3f}, {hi:+.3f}]"))
ok["L2"] = all(L2); d = {l: np.median([G[m, l, "E"] - P[m, l] for m in ms]) for l in SL}; ok["L3"] = sum(v >= 0 for v in d.values()) >= 3; print("L3 median of G minus premium:", {l: round(float(v), 3) for l, v in d.items()})
q = {l: np.median([G[m, l, "E"] / G[m, l, "X"] for m in ms]) for l in SL}; ok["L4"] = all(v >= .8 for v in q.values()); print("L4 share of the own plan kept, median over models:", {l: round(float(v), 3) for l, v in q.items()}, "| beside: mean over languages first", round(float(np.median([np.mean([G[m, l, "E"] for l in AVG]) / np.mean([G[m, l, "X"] for l in AVG]) for m in ms])), 3))
ok["L5"] = len(ms) >= 4 and len(U) >= 3; en = ci(lambda m: np.mean([G[m, l, "E"] for l in AVG]) - G[m, "eng", "E"]); print(f"beside: gain of the languages minus gain of English {en[0]:+.3f} [{en[1]:+.3f}, {en[2]:+.3f}] (does the gap close?)")
print(ok, "" if ok["L5"] else "INTERIM: no verdict")
EST = []
for m in ms:   # one model: interval over windows (paired), G of the English plan minus premium and minus split
    bs = rng.integers(WIN[0], WIN[-1] + 1, (1000, len(WIN))); v = []
    for idx in bs:
        en = lk(m, "eng", "u16", idx); g = [bits(m, l, lk(m, l, "E@5", idx), idx) for l in AVG]; gap = [np.mean([lk(m, l, k, idx) for l in AVG]) - lk(m, "eng", k, idx) for k in ("u16", "E@5")]; pr = np.mean([bits(m, l, en, idx) for l in AVG]); v.append((np.mean(g) - np.mean([bits(m, l, en, idx) for l in AVG]), np.mean(g) - np.mean([bits(m, l, lk(m, l, "split@5", idx), idx) for l in AVG]), gap[1] - gap[0], pr))
    g0, g1 = [np.mean([lk(m, l, k, WIN) for l in AVG]) - lk(m, "eng", k, WIN) for k in ("u16", "E@5")]
    PR = np.percentile([x[3] for x in v], [2.5, 97.5]); p0 = np.mean([P[m, l] for l in AVG]); EST += [m] if PR[0] > 0 else []; print(f"{m}: G of the English plan {np.mean([G[m, l, 'E'] for l in AVG]):+.3f}, surcharge per token {p0:+.3f} [{PR[0]:+.3f}, {PR[1]:+.3f}]", "" if PR[0] > 0 else "NOT ESTABLISHED: L3 is met almost for free")
    q = np.percentile(np.array(v), [2.5, 97.5], axis=0); e = np.mean([G[m, l, "E"] for l in AVG]); print(f"{m} ({len(AVG)} languages) minus premium {e - np.mean([P[m, l] for l in AVG]):+.3f} [{q[0,0]:+.3f}, {q[1,0]:+.3f}], minus split {e - np.mean([G[m, l, 'split'] for l in AVG]):+.3f} [{q[0,1]:+.3f}, {q[1,1]:+.3f}]; ln KL gap to English {g0:.2f} -> {g1:.2f}, change [{q[0,2]:+.3f}, {q[1,2]:+.3f}]")
if len(U) > 2:   # does one family carry the result?
    for u in U:
        r = [m for m, g in zip(ms, fam) if g != u]; print(f"without {u}: G of the English plan minus split, four Slavic {np.mean([np.mean([G[m, l, 'E'] - G[m, l, 'split'] for l in SL]) for m in r]):+.3f}; median G minus premium", {l: round(float(np.median([G[m, l, 'E'] - P[m, l] for m in r])), 3) for l in SL}, "share", {l: round(float(np.median([G[m, l, 'E'] / G[m, l, 'X'] for m in r])), 3) for l in SL})
print("beside, added after three models, not a rule: L3 only for models with an established surcharge", EST, {l: round(float(np.median([G[m, l, "E"] - P[m, l] for m in EST])), 3) for l in SL} if EST else None)
