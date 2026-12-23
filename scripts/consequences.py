#!/usr/bin/env python3
"""What a surcharge of 0.2-0.6 bit means. NTREX (and FLORES), healthy not adapted models, rotation 0.
1) memory for the same loss per token: bits factor (4 + delta)/4, token factor, product; 2) positions where the most likely next token changes under a 4-bit cache (q4_0/q4_0, engine rotation), per 100 tokens and per 100 English words of the same text (corrected 23.12: before, words of each language, but translations differ in the number of words)."""
import csv, io, json, sys
sys.path.insert(0, "scripts")
import numpy as np
import recount_support as S, recount_d6 as R
from recount_bits import git, ROOT
ref = sys.argv[1] if len(sys.argv) > 1 else "6229881"; J = json.loads(git("show", f"{ref}:results/2026-12-22_support/ids_meta.json")); M = S.load(ref); one = np.ones((1, 32))
ad = {S.norm(r["adapted_repo"]) for r in csv.DictReader(open(ROOT / "results/paper/ADAPT_PAIRS.csv"))}; H = [m for m in M if m not in ad and M[m]["family"] != "Qwen2.5"]
T = {}
for d in S.DIRS:
    for f in git("ls-tree", "-r", "--name-only", ref, d).split():
        if not f.endswith("/windows.csv") or ".rot" in f: continue
        m = S.norm(json.loads(git("show", f"{ref}:{f[:-11]}meta.json"))["repo"])
        for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{f}"))):
            if r["variant"] == "a" and (r["scheme"].startswith("ggml:q4_0:q4_0") or r["scheme"] == "u16"): T.setdefault((m, r["corpus"], r["lang"], r["scheme"][:4]), {})[int(r["window"])] = (float(r["n"]), float(r["top1"]), float(r["nq"]) - float(r["nfp"]), float(r["nfp"]))
T = {k: np.array([v[w] for w in range(32)]) for k, v in T.items() if len(v) == 32 and k[1] in ("ntrex", "flores")}
W = np.stack([np.bincount(r, minlength=32) for r in np.random.default_rng(0).integers(0, 32, (5000, 32))]).astype(float)
for c in ("ntrex", "flores"):
    w = {g: np.array(J["words"][c][g], float) for g in ("eng", *S.LANGS.values())}
    print(f"\n== {c}: memory for the same KL per token as English at 16 levels (4 bits); median over models [min, max]; rotation 0 only")
    for l, g in S.LANGS.items():
        z = [(S.bits(M[m], c, g, one)[0], M[m]["T"][c, g, 16][:, 0].sum() / M[m]["T"][c, "eng", 16][:, 0].sum()) for m in H if S.bits(M[m], c, g, one) is not None]
        a = np.array([(1 + d / 4, t, (1 + d / 4) * t) for d, t in z]); print(f"  {l} n={len(z)}: bits x{np.median(a[:, 0]):.2f} [{a[:, 0].min():.2f}, {a[:, 0].max():.2f}], tokens x{np.median(a[:, 1]):.2f}, together x{np.median(a[:, 2]):.2f} [{a[:, 2].min():.2f}, {a[:, 2].max():.2f}]")
    for s, n in (("ggml", "q4_0/q4_0 with engine rotation"), ("u16:"[:3], "")):
        if not n: continue
        print(f"== {c}: changed top choice, {n}: per 100 tokens (per 100 English words of the same text)")
        acc = {}
        for m in H:
            e = T.get((m, c, "eng", s)); o = []
            if e is None: continue
            for l, g in (("EN", "eng"), *S.LANGS.items()):
                x = T.get((m, c, g, s))
                if x is None: continue
                a, b = 100 * x[:, 1].sum() / x[:, 0].sum(), 100 * x[:, 1].sum() / w["eng"].sum(); o.append(f"{l} {a:.1f} ({b:.1f})")
                if l != "EN":
                    q = lambda W, den: (W @ x[:, 1]) / (W @ (x[:, 0] if den else w["eng"])) - (W @ e[:, 1]) / (W @ (e[:, 0] if den else w["eng"])); acc.setdefault(l, []).append((100 * q(one, 1)[0], 100 * q(one, 0)[0], *np.percentile(100 * q(W, 1), [2.5, 97.5])))
            print(f"  {m:22s}", "  ".join(o))
        for l, v in acc.items():
            v = np.array(v); print(f"  {l} minus EN, median over {len(v)} models: {np.median(v[:, 0]):+.2f} per 100 tokens, {np.median(v[:, 1]):+.2f} per 100 English words of the same text; window interval above zero in {(v[:, 2] > 0).sum()}, below in {(v[:, 3] < 0).sum()}")
