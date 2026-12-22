#!/usr/bin/env python3
"""EXPLORATORY, after seeing the interim delta (bbd9499): what goes with delta inside a model? No verdict of D1-D5.
delta: own recount (recount_support.json, rotation 0); tokens and NLL per character: columns of the branch's delta.csv (not recomputed)."""
import csv, io, itertools, json, sys
sys.path.insert(0, "scripts")
import numpy as np
from recount_bits import git
R = json.load(open("results/paper/recount_support.json")); ref = R["ref"]
K = dict(deu="DE", ces="CS", pol="PL", bul="BG", ukr="UK", tur="TR", ell="EL"); A = {"olmo-2-1b": "olmo-2-0425-1b", "qwen3-1.7b": "qwen3-1.7b-base", "smollm3-3b": "smollm3-3b-base"}
row = []; worst = 0
for r in csv.DictReader(io.StringIO(git("show", f"{ref}:results/2026-12-22_support/delta.csv"))):
    if r["model"] not in ("eurollm-1.7b", "gemma-3-4b-pt", "llama-3.2-3b", "olmo-2-1b", "qwen3-1.7b", "smollm3-3b"): continue  # the models seen before rule D6
    d = R["delta"][f"{A.get(r['model'], r['model'])}|{r['corpus']}|{K[r['lang']]}"][0]; worst = max(worst, abs(d - float(r["delta"])))
    row.append((r["corpus"], r["model"], K[r["lang"]], d, float(r["ln_tokens_per_char_vs_eng"]), float(r["ln_nll_per_char_vs_eng"])))
print(f"largest |own delta - branch delta| over {len(row)} cells: {worst:.6f}")
def within(rs, k):
    ms = sorted({r[1] for r in rs}); f = lambda j: np.concatenate([np.array([r[j] for r in rs if r[1] == m]) - np.mean([r[j] for r in rs if r[1] == m]) for m in ms]); return np.corrcoef(f(3), f(k))[0, 1]
for c in ("flores", "ntrex"):
    rs = [r for r in row if r[0] == c and r[1] != "eurollm-1.7b"]; ms = sorted({r[1] for r in rs})
    print(f"\n{c}: {len(rs)} cells, {len(ms)} models. r inside models: delta with ln NLL/char {within(rs, 5):+.2f}, with ln tokens/char {within(rs, 4):+.2f}")
    for m in ms:
        o = [r for r in rs if r[1] != m]; s = [r for r in rs if r[1] == m]
        print(f"  {m:14s} alone: NLL {np.corrcoef([r[3] for r in s], [r[5] for r in s])[0, 1]:+.2f}, tokens {np.corrcoef([r[3] for r in s], [r[4] for r in s])[0, 1]:+.2f} ({len(s)} languages) | without it: NLL {within(o, 5):+.2f}, tokens {within(o, 4):+.2f}")
    g = {(r[1], r[2]): r[3] for r in rs}; v = [g[m, "UK"] - np.mean([g[m, l] for l in ("DE", "PL", "CS")]) for m in ms]; b = [np.mean(x) for x in itertools.product(v, repeat=len(v))]
    print(f"  UK minus mean(DE, PL, CS), rotation 0: {np.mean(v):+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}] over models;", {m: round(x, 2) for m, x in zip(ms, v)})
    for l in ("PL", "CS", "BG", "TR", "EL", "DE", "UK"):
        x = [g[m, l] for m in ms if (m, l) in g]
        if x: print(f"  {l}: mean {np.mean(x):+.2f}, median {np.median(x):+.2f}, positive {sum(y > 0 for y in x)}/{len(x)}")
