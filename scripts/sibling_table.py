#!/usr/bin/env python3
"""All twelve rows of the sibling table: four pairs, cache on NTREX and WMT24++, weights on NTREX. Own code, from the window sums.
Surcharge = bits above 4 a language needs for the KL per token of English at 16 levels. effect = surcharge in the sibling minus surcharge in the model taught the language.
not taught = second model minus first; placebo = largest |difference of two languages neither was taught| / 2, the same mean of two that the effect is (description, after the data).
    python3 scripts/sibling_table.py > results/paper/sibling_table.txt     # also writes results/paper/sibling_table.json"""
import csv, io, itertools, json, numpy as np
from recount_bits import git, crossing, ROOT
B, G = "origin/claude/2026-12-22-bits", "origin/claude/2026-12-23-big"; S = "results/2026-12-22_support"; LV = (8, 11, 16, 23, 32, 64); N = 10000
CODE = dict(eng="EN", deu="DE", ces="CS", pol="PL", bul="BG", ukr="UK", tur="TR", ell="EL"); rng = np.random.default_rng(0); ix = np.vstack([np.arange(32), rng.integers(0, 32, (N, 32))])
PAIRS = (("Gemma-3-4B", "mamaylm-4b", "ukr", "bggpt-4b", "bul", (B, f"{S}/data"), (B, f"{S}/wq_siblings")),
         ("Gemma-2-9B", "mamaylm-9b", "ukr", "bggpt-9b", "bul", (G, "results/2026-12-23_big/data_9b"), (B, f"{S}/wq_siblings")),
         ("Mistral-7B", "bielik-7b", "pol", "leolm-7b", "deu", (B, f"{S}/data"), (G, "results/2026-12-23_big/wq_7b")),
         ("Llama-2-7B", "qra-7b", "pol", "leolm-llama2-7b", "deu", (B, f"{S}/data"), (B, f"{S}/wq_da13")))
def add(T, k, r, kl): T.setdefault(k, np.full((32, 2), np.nan))[int(r["window"])] = float(r["n"]), float(r[kl])
def cache(src, m, c):
    T = {}
    for r in csv.DictReader(io.StringIO(git("show", f"{src[0]}:{src[1]}/{m}.legacy32/windows.csv"))):
        if (r["corpus"], r["variant"]) == (c, "a") and not r["partner"] and r["scheme"][0] == "u": add(T, (r["lang"], int(r["scheme"][1:])), r, "kl")
    return T
def weights(src, m):
    T = {}
    for f in git("ls-tree", "-r", "--name-only", *src).split():
        if f"/{m}." in f and "/ntrexwq_" in f:
            for r in csv.DictReader(io.StringIO(git("show", f"{src[0]}:{f}"))):
                if r["scheme"][0] == "w": add(T, (f.rsplit("_", 1)[1][:-4], int(r["scheme"][1:])), r, "kl_sum")
    return T
def sur(T):
    f = lambda l, x: np.log(T[l, x][ix, 1].sum(1) / T[l, x][ix, 0].sum(1)); return {l: crossing(np.log2(LV), np.stack([f(l, x) for x in LV], 1), f("eng", 16))[0] - 4 for l in CODE if l != "eng" and all((l, x) in T and np.isfinite(T[l, x]).all() for x in LV)}
def main():
    v3 = lambda v: [round(float(x), 6) for x in (v[0], *np.nanpercentile(v[1:], [2.5, 97.5]))]; rows = []
    for base, a, la, b, lb, cs, ws in PAIRS:
        for kind, c in (("cache", "ntrex"), ("cache", "wmt24pp"), ("weights", "ntrex")):
            A, Z = (sur(cache(cs, m, c) if kind == "cache" else weights(ws, m)) for m in (a, b)); d = {l: Z[l] - A[l] for l in A if l in Z}; x, y = d[la], -d[lb]; m = (x + y) / 2; o = [l for l in d if l not in (la, lb)]
            P = [(abs(d[p] - d[q])[:], p, q) for p, q in itertools.combinations(o, 2)]; pl = max(P, key=lambda t: t[0][0]) if P else None
            r = dict(base=base, kind=kind, corpus=c, first=a, second=b, taught=[CODE[la], CODE[lb]], effect_first=v3(x), effect_second=v3(y), mean=v3(m), not_taught={CODE[l]: v3(d[l]) for l in o}, placebo=round(float(pl[0][0] / 2), 4) if pl else None, placebo_pair=[CODE[pl[1]], CODE[pl[2]]] if pl else None, placebo_pairs=len(P), share_above=round(float((m[1:] > np.max([t[0][1:] / 2 for t in P], 0)).mean()), 3) if P else None, rule="description, after the data" if (base, kind) == ("Gemma-3-4B", "cache") else "written before the data"); rows.append(r)
            s = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"; print(f"{base} {kind} {c}: {r['taught'][0]} {s(r['effect_first'])} {r['taught'][1]} {s(r['effect_second'])} mean {s(r['mean'])} | not taught, {b} minus {a}:", " ".join(f"{k} {s(t)}" for k, t in r["not_taught"].items()), f"| placebo {r['placebo']} {r['placebo_pair']} of {len(P)}; effect above all of them in {r['share_above']} | {r['rule']}")
    src = dict(bits=git("rev-parse", "--short=8", B).strip(), big=git("rev-parse", "--short=8", G).strip()); print(src); json.dump(dict(source=src, rows=rows), open(ROOT / "results/paper/sibling_table.json", "w"), indent=1)

if __name__ == "__main__": main()
