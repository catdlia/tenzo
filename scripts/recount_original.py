#!/usr/bin/env python3
"""Own recount of D-A11: is a language still dearer than English when ENGLISH is the translation? bits_direction.py was not opened.
Rule (PLAN section 16 with the changes of 13:06, before the data): "remains" if the lower limits of rev and of rev minus half of NTREX are both above zero; same text and per token apart.
Bootstrap: windows (one draw per corpus, shared by the models), then models. Usage: recount_original.py [ref]"""
import csv, io, json, sys, numpy as np
from recount_bits import git, crossing
REF = sys.argv[1] if len(sys.argv) > 1 else "4c567f3a"; P = "results/2026-12-22_support"; MS = ("tinyllama-1.1b.fp32", "salamandra-2b.legacy32", "gemma-2-2b-it.legacy32", "granite-3.3-2b.legacy32", "falcon3-3b.legacy32", "phi-4-mini.legacy32")
L = ("ces", "deu", "tur", "pol", "ukr"); W18 = ("ces", "deu", "tur"); LV = (8, 11, 16, 23, 32, 64); NB = 4000; rng = np.random.default_rng(0); draw = lambda: np.vstack([np.arange(32), rng.integers(0, 32, (NB, 32))])
q = lambda v: f"{v[0]:+.3f} [{np.nanpercentile(v[1:], 2.5):+.3f}, {np.nanpercentile(v[1:], 97.5):+.3f}]"
def rows(path, key):
    T = {}
    for r in csv.DictReader(io.StringIO(git("show", f"{REF}:{path}"))):
        if r["scheme"][0] == "u" and r.get("variant", "a") == "a" and not r.get("partner") and int(r["scheme"][1:]) in LV and r["corpus"] == key[0] and r["lang"] in key[1]: T.setdefault((r["lang"], int(r["scheme"][1:])), {})[int(r["window"])] = float(r["n"]), float(r["kl_sum" if "kl_sum" in r else "kl"])
    return {k: np.array([v[i] for i in range(32)]) for k, v in T.items()}
C = [f"rev{l}" for l in L] + ["fwd18", "ntrex"]; IX = {c: draw() for c in C}; Z = {}; mono = 0
for m in MS:
    for c in C:
        ls = (c[3:],) if c[:3] == "rev" else W18 if c == "fwd18" else L
        T = rows(f"{P}/data/{m}/windows.csv", (c, ("eng", *ls))) if c == "ntrex" else {k: v for l in ("eng", *ls) for k, v in rows(f"{P}/wmtrev/data/{m}/{c}_{l}.csv", (c, (l,))).items()}
        lv = [x for x in LV if ("eng", x) in T]; mono += sum(np.any(np.diff([T[l, x][:, 1].sum() for x in lv]) >= 0) for l in ("eng", *ls))
        s = lambda l, x, i: T[l, x][IX[c], i].sum(1)
        for l in ls:
            for text in (1, 0): f = lambda a, x: np.log(s(a, x, 1) / (1 if text else s(a, x, 0))); Z[m, c, l, text] = crossing(np.log2(lv), np.stack([f(l, x) for x in lv], 1), f("eng", 16))[0] - 4
            Z[m, c, l, "tokens"] = np.log(s(l, 16, 0) / s("eng", 16, 0)) / np.log(4)
print("ref", git("rev-parse", "--short", REF).strip(), "| cells where KL does not fall with the levels:", mono); pick = np.vstack([np.arange(6), rng.integers(0, 6, (NB, 6))])
def pool(kind, ls, t, models=range(6)):
    a = np.array([np.mean([Z[MS[i], kind if kind != "rev" else f"rev{l}", l, t] for l in ls], 0) for i in models]); k = np.vstack([np.arange(len(a)), rng.integers(0, len(a), (NB, len(a)))]) if len(a) != 6 else pick; return a[k, np.arange(NB + 1)[:, None]].mean(1)
for t, n in ((1, "SAME TEXT"), (0, "PER TOKEN")):
    r, x = pool("rev", L, t), pool("ntrex", L, t); d = r - x / 2; ok = lambda v: np.nanpercentile(v[1:], 2.5) > 0
    print(f"== {n}: English is the translation {q(r)} | NTREX {q(x)} | rev minus half of NTREX {q(d)} | rev minus NTREX {q(r - x)} | verdict: {'remains' if ok(r) and ok(d) else 'other'}")
    for u in L: k = [l for l in L if l != u]; a, b = pool("rev", k, t), pool("ntrex", k, t); print(f"   without {u}: {q(a)} {'remains' if ok(a) and ok(a - b / 2) else 'other'}", end=";")
    print("\n   by language, rev / NTREX:", " ".join(f"{l} {pool('rev', (l,), t)[0]:+.2f}/{pool('ntrex', (l,), t)[0]:+.2f}" for l in L)); print("   by model, rev:", " ".join(f"{m.split('.')[0]} {np.mean([Z[m, f'rev{l}', l, t][0] for l in L]):+.2f}" for m in MS), "| cells below zero", sum(Z[m, f"rev{l}", l, t][0] < 0 for m in MS for l in L), "of 30")
    f, g = pool("fwd18", W18, t), pool("rev", W18, t); print(f"   inside WMT18, CS DE TR: English original {q(f)}, English translation {q(g)}, difference {q(f - g)}")
for c in ("rev", "ntrex"): a, b = pool(c, L, 1), pool(c, L, "tokens"); print(f"{c}: tokens {q(b)}, rest on the same text {q(a - b)}, token share {b[0] / a[0]:.2f}")
