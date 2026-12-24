#!/usr/bin/env python3
"""Qwen3-8B, the second model that hardly pays for the same text: mean of seven languages, interval over windows, the share of single windows in the loss of English, the same without the largest one, and at other anchors. NTREX. Description, after the data.
Usage: recount_qwen8.py [ref]"""
import sys, numpy as np
import recount_support as S
from recount_bits import git, crossing
ref = sys.argv[1] if len(sys.argv) > 1 else "744cfe79"; M = S.load(ref); L = list(S.LANGS.values()); LV = (8, 11, 16, 23, 32, 64); rng = np.random.default_rng(0)
q = lambda v: f"{v[0]:+.3f} [{np.nanpercentile(v[1:], 2.5):+.3f}, {np.nanpercentile(v[1:], 97.5):+.3f}]"
def mean7(T, text, tgt=16, drop=()):
    keep = np.array([i for i in range(32) if i not in drop]); ix = np.vstack([keep, keep[rng.integers(0, len(keep), (2000, len(keep)))]]); lv = [x for x in LV if ("ntrex", "eng", x) in T]
    f = lambda l, x: np.log(T["ntrex", l, x][ix, 1].sum(1) / (1 if text else T["ntrex", l, x][ix, 0].sum(1))); e = f("eng", tgt)
    z = np.array([crossing(np.log2(lv), np.stack([f(l, x) for x in lv], 1), e)[0] - np.log2(tgt) for l in L]); return np.vstack([z.mean(0)[None], z])
print("ref", git("rev-parse", "--short", ref).strip())
for m in ("qwen3-1.7b-base", "qwen3-8b-base", "qwen3-14b-base"):
    m = next(k for k in M if k.startswith(m[:-5])); T = M[m]["T"]; k = T["ntrex", "eng", 16][:, 1]; top = np.argsort(-k)[:3]; print("==", m, "| largest English windows, share of its loss:", " ".join(f"{i}: {k[i] / k.sum():.2f}" for i in top))
    for t, n in ((1, "same text"), (0, "per token")):
        z = mean7(T, t); print(f"  {n}: mean {q(z[0])} |", " ".join(f"{c} {z[i + 1][0]:+.2f}" for i, c in enumerate(S.LANGS)), "| without the largest window", q(mean7(T, t, drop=(top[0],))[0]), "| anchor 8", q(mean7(T, t, 8)[0]), "| anchor 32", q(mean7(T, t, 32)[0]))
    print("  KL per token at 16 levels:", " ".join(f"{c} {T['ntrex', l, 16][:, 1].sum() / T['ntrex', l, 16][:, 0].sum():.4f}" for c, l in (("EN", "eng"), *S.LANGS.items())))
