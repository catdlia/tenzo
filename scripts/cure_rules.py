#!/usr/bin/env python3
"""Conditions L2-L5 of paper/CRITERION_PROPOSAL.md from the G tables of the fix branch (model, lang, budget, plan, G_bits, premium_bits), budget 5 = uniform 16 levels.
Readings of the points the text left open were fixed after the first model (Llama-3.2-1B) and before the others; the stricter one decides. Usage: cure_rules.py [ref]"""
import csv, io, sys
import numpy as np
from recount_bits import git
FAM = {"eurollm": "EuroLLM", "qwen3": "Qwen3", "llama-3": "Llama-3", "salamandra": "Salamandra", "gemma-2": "Gemma-2", "granite": "Granite", "olmo-2": "OLMo-2"}
ref = sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-22-fix"; G, P = {}, {}
for f in git("ls-tree", "-r", "--name-only", ref, "results/2026-12-22_fix").split():
    if f.rsplit("/", 1)[-1].startswith("G") and f.endswith(".csv"):
        for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{f}"))):
            if r["budget"] == "5": G[r["model"], r["lang"], r["plan"]] = float(r["G_bits"]); P[r["model"], r["lang"]] = float(r["premium_bits"])
SL = ("ukr", "pol", "ces", "bul"); ALL = (*SL, "deu", "tur", "ell"); ms = sorted({k[0] for k in G}); fam = [next(v for k, v in FAM.items() if m.startswith(k)) for m in ms]; U = sorted(set(fam)); rng = np.random.default_rng(0)
ms_ok = [m for m in ms if all((m, l, p) in G for l in ALL for p in ("E", "X", "split", "R0", "R1", "R2"))]; assert ms_ok == ms, "incomplete model"
def ci(f):   # f(model) -> value; mean over families, bootstrap over families
    v = np.array([np.mean([f(m) for m, g in zip(ms, fam) if g == u]) for u in U]); lo, hi = np.percentile(v[rng.integers(0, len(U), (10000, len(U)))].mean(1), [2.5, 97.5]) if len(U) > 1 else (np.nan, np.nan); return v.mean(), lo, hi
print("fix", git("rev-parse", "--short", ref).strip(), len(ms), "models", len(U), "families:", *ms); ok = {}
rnd = lambda m, l: np.mean([G[m, l, f"R{i}"] for i in range(3)]); L2 = []
for n, S in (("four Slavic", SL), ("seven", ALL)):
    for t, f in (("G of the English plan", lambda m: np.mean([G[m, l, "E"] for l in S])), ("  minus split", lambda m: np.mean([G[m, l, "E"] - G[m, l, "split"] for l in S])), ("  minus random", lambda m: np.mean([G[m, l, "E"] - rnd(m, l) for l in S]))):
        a, lo, hi = ci(f); L2.append(lo > 0); print(f"L2 {n:12s} {t:24s} {a:+.3f} [{lo:+.3f}, {hi:+.3f}]")
ok["L2"] = all(L2); d = {l: np.median([G[m, l, "E"] - P[m, l] for m in ms]) for l in SL}; ok["L3"] = sum(v >= 0 for v in d.values()) >= 3; print("L3 median of G minus premium:", {l: round(float(v), 3) for l, v in d.items()})
q = {l: np.median([G[m, l, "E"] / G[m, l, "X"] for m in ms]) for l in SL}; ok["L4"] = all(v >= .8 for v in q.values()); print("L4 share of the own plan kept, median over models:", {l: round(float(v), 3) for l, v in q.items()}, "| beside: mean over seven languages first", round(float(np.median([np.mean([G[m, l, "E"] for l in ALL]) / np.mean([G[m, l, "X"] for l in ALL]) for m in ms])), 3))
ok["L5"] = len(ms) >= 4 and len(U) >= 3; en = ci(lambda m: np.mean([G[m, l, "E"] for l in ALL]) - G[m, "eng", "E"]); print(f"beside: gain of the languages minus gain of English {en[0]:+.3f} [{en[1]:+.3f}, {en[2]:+.3f}] (does the gap close?)")
print(ok, "" if ok["L5"] else "INTERIM: no verdict")
