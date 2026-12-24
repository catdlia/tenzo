"""Recount of long, part 1 (LENGTH.md): rules L1, L2 with L-A1. Written from PLAN.md; the author's scripts were not opened. python longctx.py -> ../longctx.json"""
import csv, io, json, pathlib, subprocess as sp
import numpy as np
from scipy.stats import t as T
H = pathlib.Path(__file__).resolve().parent; g = lambda f: sp.run(["git", "-C", str(H), "show", "origin/claude/2026-12-22-long:results/2026-12-22_long/" + f], capture_output=True, text=True, check=True).stdout
MS = ("llama-3.2-3b", "qwen3-1.7b", "smollm3-3b", "granite-3.3-2b", "gemma-3-4b-pt"); LG = ("ukr", "pol", "ces", "deu"); ARM = ("A256", "A512", "A1024", "A2048", "A4096"); GR = (8, 16, 32, 64); B = 10000
W = np.vstack([np.ones(24), np.random.default_rng(1).multinomial(24, np.ones(24) / 24, B)]); R = {}
def ti(v): v = np.asarray(v, float); h = T.ppf(.975, len(v) - 1) * v.std(ddof=1) / len(v) ** .5; return [round(float(x), 3) for x in (v.mean(), v.mean() - h, v.mean() + h)]
ci = lambda v: [round(float(x), 3) for x in (v[0], *np.percentile(v[1:], [2.5, 97.5]))]
D = {}; C = {}
for m in MS:
    for r in csv.DictReader(io.StringIO(g(f"data/{m}/blocks.csv"))):
        k = m, r["lang"], r["arm"], r["scheme"]; D.setdefault(k, np.full((24, 4), np.nan))[int(r["window"])] = float(r["n"]), float(r["kl_sum"]), -float(r["lp_fp_sum"]), float(r["context_tokens"])
assert all(np.isfinite(v).all() for v in D.values()); schemes = sorted({k[3] for k in D}); mono = sum(not np.all(np.diff([D[m, l, a, f"u{x}"][:, 1].sum() for x in GR]) < 0) for m in MS for l in ("eng", *LG) for a in {k[2] for k in D})
lk = lambda m, l, a, s, text=False: np.log(W @ D[m, l, a, s][:, 1]) - (0 if text else np.log(W @ D[m, l, a, s][:, 0]))
def dl(m, l, a, text=False):
    x = np.log2(GR); y = np.stack([lk(m, l, a, f"u{L}", text) for L in GR], 1); t = lk(m, "eng", a, "u16", text); i = np.clip((y > t[:, None]).sum(1) - 1, 0, 2); k = np.arange(len(y)); return x[i] + (y[k, i] - t) / (y[k, i] - y[k, i + 1]) - 4
R["checks"] = dict(schemes=schemes, not_monotone=mono, same_tokens_in_all_arms=all(np.array_equal(D[m, l, a, "u16"][:, 0], D[m, l, "A256", "u16"][:, 0]) for m in MS for l in ("eng", *LG) for a in ARM))
for text in (False, True):
    q = {(m, a): np.mean([dl(m, l, a, text) for l in LG], 0) for m in MS for a in ARM}; o = R["same text" if text else "per token"] = {}
    o["by model"] = {m: dict(A256=ci(q[m, "A256"]), A4096=ci(q[m, "A4096"]), change=ci(q[m, "A4096"] - q[m, "A256"]), all_lengths=[round(float(q[m, a][0]), 3) for a in ARM]) for m in MS}
    ch = np.stack([q[m, "A4096"] - q[m, "A256"] for m in MS]); o["change over families, t"] = ti(ch[:, 0]); o["change over documents, five models fixed"] = ci(ch.mean(0)); o["without Gemma-3"] = ti(ch[:4, 0]); o["level"] = {a: ti([q[m, a][0] for m in MS]) for a in ARM}; o["level A4096, Slavic only"] = ti([np.mean([dl(m, l, "A4096", text)[0] for l in LG[:3]]) for m in MS])
    o["by language, change"] = {l: ti([dl(m, l, "A4096", text)[0] - dl(m, l, "A256", text)[0] for m in MS]) for l in LG}
c = R["per token"]["change over families, t"]; R["L1"] = "growth below 0.10" if c[2] < .1 else "confirmed" if c[1] > 0 and c[0] >= .1 else "undetermined"
r = {l: [lk(m, l, "A4096", "u16")[0] - lk(m, l, "A256", "u16")[0] for m in MS] for l in ("eng", *LG)}; L2 = {l: ti(v) for l, v in r.items()}; R["ln KL growth"] = L2; R["L2"] = "not for every language" if any(v[2] < np.log(1.1) for v in L2.values()) else "confirmed" if all(v[1] > 0 for v in L2.values()) else "undetermined"
R["KL factor by model"] = {m: dict(eng=round(float(np.exp(r["eng"][i])), 2), others=round(float(np.exp(np.mean([r[l][i] for l in LG]))), 2)) for i, m in enumerate(MS)}
w = D["qwen3-1.7b", "eng", "A256", "u16"][:, 1]; o = np.argsort(-w); R["Qwen3, English, A256"] = dict(share_of_top_three=round(float(w[o[:3]].sum() / w.sum()), 3), windows=o[:3].tolist())
def without(m, drop):
    global W; W0 = W; z = np.ones((2, 24)); z[:, drop] = 0; W = z; v = np.mean([dl(m, l, "A4096") - dl(m, l, "A256") for l in LG], 0)[0]; W = W0; return round(float(v), 3)
R["change without the three heaviest English windows at A256"] = {m: without(m, np.argsort(-D[m, "eng", "A256", "u16"][:, 1])[:3]) for m in MS}
Z = {}
for a, b in (("P4096", "A256"), ("F4096", "P4096"), ("A4096", "F4096")): Z[f"{a} - {b}"] = ti([np.mean([dl(m, l, a)[0] - dl(m, l, b)[0] for l in LG]) for m in MS])
R["decomposition"] = Z
# equal number of context tokens: ln KL of each arm interpolated over log2 of the mean context length, range shared with English
def eq(m):
    v = []
    tk = lambda l: np.log2([D[m, l, a, "u16"][:, 3].mean() for a in ARM])
    for l in LG:
        lo, hi = tk(l)[0], tk("eng")[-1]; f = lambda ll, s, x: np.interp(x, tk(ll), [lk(m, ll, a, s)[0] for a in ARM])
        def d(x): y = [f(l, f"u{L}", x) for L in GR]; t = f("eng", "u16", x); i = min(max(sum(z > t for z in y) - 1, 0), 2); return 3 + i + (y[i] - t) / (y[i] - y[i + 1]) - 4
        v.append(d(hi) - d(lo))
    return np.mean(v)
R["change at equal context tokens"] = ti([eq(m) for m in MS]); R["most context tokens in one window"] = int(max(v[:, 3].max() for v in D.values()))
(H.parent / "longctx.json").write_text(json.dumps(R, indent=1))
for k, v in R.items(): print(k, json.dumps(v) if not isinstance(v, dict) else ""); [print("   ", a, b) for a, b in v.items()] if isinstance(v, dict) else 0
