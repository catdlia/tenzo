#!/usr/bin/env python3
"""Share of positions whose most likely next token changes under compression ("flips"), siblings, from stored windows.csv.
Description after the data: no rule, no verdict. Not a task and not the quality of answers.
effect  = half of [(flips of x in the y-model - in the x-model) + (flips of y in the x-model - in the y-model)], percentage points;
          per token, and on the same text (flips per 100 English tokens of that text). > 0: the taught language flips less than in the sibling.
ratio   = geometric mean over the two taught languages of flips in the own model / flips in the sibling; < 1: fewer flips in the own model. Its placebo is the same ratio for the most different pair of untaught languages.
placebo = the largest |half-difference| of two untaught languages (English excluded); 32 windows resampled, 10000 draws, 95 %.
Usage: python3 flips.py   ->  flips.csv, effects.csv beside this file."""
import csv, itertools, pathlib, numpy as np
H = pathlib.Path(__file__).resolve().parent; S = H.parent
PAIRS = [("4B", "mamaylm-4b", "ukr", "bggpt-4b", "bul"), ("9B", "mamaylm-9b", "ukr", "bggpt-9b", "bul"), ("Mistral-7B", "bielik-7b", "pol", "leolm-7b", "deu"),
         ("Mistral-7B, second German", "bielik-7b", "pol", "occiglot-7b", "deu"), ("Llama-2-7B", "qra-7b", "pol", "leolm-llama2-7b", "deu")]
BASE = {"4B": "gemma-3-4b-it", "9B": "gemma-2-9b-it", "Mistral-7B": "mistral-7b", "Mistral-7B, second German": "mistral-7b", "Llama-2-7B": "llama-2-7b"}
W = np.vstack([np.ones(32), np.random.default_rng(0).multinomial(32, [1 / 32] * 32, 10000)])
SRC = {"cache": [S / "data", S.parent / "2026-12-22_bits/data"], "weights": [S / "wq_siblings", S / "wq_da13"]}
ci = lambda v: [v[0], *np.quantile(v[1:], [.025, .975])]


def load(kind, m):
    t = {}
    for d in SRC[kind]:
        D = d / f"{m}.legacy32"
        fs = [D / "windows.csv"] if kind == "cache" else sorted(D.glob("ntrexwq_*.csv"))
        for r in (r for p in fs if p.exists() for r in csv.DictReader(open(p))):
            if r.get("variant", "a") == "a" and not r.get("partner") and r["scheme"] in ("u16", "u8", "w16", "w8"):
                k = (r["corpus"].removesuffix("wq"), "u" + r["scheme"][1:], r["lang"])
                t.setdefault(k, np.full((32, 2), np.nan))[int(r["window"])] = float(r["n"]), float(r["top1"] if "top1" in r else r["top1_changes"])
        if t:
            break
    return {k: v for k, v in t.items() if not np.isnan(v).any()}


rows, eff = [], []
for kind in SRC:
    for tag, a, x, b, y in PAIRS:
        A, B, O = load(kind, a), load(kind, b), load(kind, BASE[tag])
        for c, s in itertools.product(("ntrex", "wmt24pp"), ("u16", "u8")):
            L = sorted(l for (cc, ss, l) in A if (cc, ss) == (c, s) and (c, s, l) in B)
            if x not in L or y not in L:
                continue
            f = lambda T, l: 100 * (W @ T[c, s, l][:, 1]) / (W @ T[c, s, l][:, 0])
            g = lambda T, l: 100 * (W @ T[c, s, l][:, 1]) / (W @ T[c, s, "eng"][:, 0]) if (c, s, "eng") in T else np.full(len(W), np.nan)
            for name, T in ((a, A), (b, B), (BASE[tag], O)):
                rows += [[kind, tag, name, c, s, l, int(T[c, s, l][:, 0].sum()), int(T[c, s, l][:, 1].sum()), *(f"{v:.3f}" for v in ci(f(T, l))), f"{g(T, l)[0]:.3f}"] for l in L if (c, s, l) in T]
            for unit, h in (("token", f), ("text", g)):
                ex, ey = h(B, x) - h(A, x), h(A, y) - h(B, y)
                U = [l for l in L if l not in (x, y, "eng")]
                pl = max(((abs((h(B, p) - h(A, p) - h(B, q) + h(A, q))[0]) / 2, f"{p}-{q}") for p, q in itertools.combinations(U, 2)), default=(float("nan"), ""))
                for term, v in ((x, ex), (y, ey), ("mean", (ex + ey) / 2)):
                    eff.append([kind, tag, c, s, unit, term, *(f"{z:.3f}" for z in ci(v)), f"{pl[0]:.3f}" if term == "mean" else "", pl[1] if term == "mean" else ""])
            r = np.sqrt(f(A, x) / f(B, x) * f(B, y) / f(A, y))
            lr = {l: np.log(f(A, l) / f(B, l)) / 2 for l in L}   # the token counts cancel here, so the ratio is the same per token and on the same text
            assert all((A[c, s, l][:, 0] == B[c, s, l][:, 0]).all() for l in L), (tag, c)
            pr = max(((float(np.exp(abs(lr[p][0] - lr[q][0]))), f"{p}-{q}") for p, q in itertools.combinations(U, 2)), default=(float("nan"), ""))
            eff.append([kind, tag, c, s, "both", "ratio", *(f"{z:.3f}" for z in ci(r)), f"{1 / pr[0]:.3f}", pr[1]])
for n, h, t in (("flips.csv", ["what", "pair", "model", "corpus", "levels", "lang", "tokens", "flips", "percent", "lo95", "hi95", "flips_per_100_eng_tokens"], rows),
                ("effects.csv", ["what", "pair", "corpus", "levels", "unit", "term", "point", "lo95", "hi95", "placebo", "placebo_pair"], eff)):
    with open(H / n, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n"); w.writerow(h); w.writerows(list(dict.fromkeys(map(tuple, t))))
