#!/usr/bin/env python3
"""Own recount of rule D-A7 (bits, results/2026-12-22_support/PLAN.md, section 12): real llama.cpp weight formats against the compressed cache. bits_gguf.py was not opened."""
import csv, io, json, sys
import numpy as np
import recount_support as S, recount_d6 as R
from recount_bits import git
ref = sys.argv[1] if len(sys.argv) > 1 else "origin/claude/2026-12-22-bits"; D = "results/2026-12-22_support/gguf"; F = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K"); G = list(S.LANGS); K = list(S.LANGS.values()); AL = ["eng", *K]
X, NLL = {}, {}
for d in sorted({f.rsplit("/", 1)[0] for f in git("ls-tree", "-r", "--name-only", ref, D).split() if f.endswith(".csv")}):
    n = d.rsplit("/", 1)[1]
    if "failed" in n or not n.endswith(".cuda"): continue
    m = json.loads(git("show", f"{ref}:{d}/meta.json")); repo = S.norm(m.get("repo") or m["model"]); A = {}
    for l in AL:
        for r in csv.DictReader(io.StringIO(git("show", f"{ref}:{d}/ntrexgguf_{l}.csv"))): A.setdefault((l, r["scheme"]), np.full((32, 3), np.nan))[int(r["window"])] = float(r["n"]), float(r["kl_sum"]), float(r["nfp"])
    assert all(np.isfinite(A[l, f]).all() for l in AL for f in F), n; assert all(np.nansum(abs(A[l, "self"][:, 1])) / np.nansum(A[l, "self"][:, 0]) < 1e-6 for l in AL if (l, "self") in A)  # self is run on a few windows
    X[repo] = A
M = S.load(ref); ms = sorted(X); fam = [M[m]["family"] for m in ms]; print("bits", git("rev-parse", "--short", ref).strip(), len(ms), "models", sorted(set(fam))); assert len(ms) == len(set(fam)) == 6
one = np.ones((1, 32)); rng = np.random.default_rng(0); W = np.stack([np.bincount(i, minlength=32) for i in rng.integers(0, 32, (4000, 32))]).astype(float); pick = rng.integers(0, 6, (6, 4000)); q = lambda v: np.percentile(v, [2.5, 97.5])
kl = lambda m, l, f, w: (w @ X[m][l, f][:, 1]) / (w @ X[m][l, f][:, 0])
dg = lambda m, f, w: np.clip(np.stack([.5 * np.log2(kl(m, k, f, w) / kl(m, "eng", f, w)) for k in K], 1), -1, 2); dc = lambda m, w: np.stack([S.bits(M[m], "ntrex", k, w) for k in K], 1)
c_ = lambda a: a - a.mean(-1, keepdims=True); cor = lambda a, b: (c_(a) * c_(b)).sum(-1) / np.sqrt((c_(a) ** 2).sum(-1) * (c_(b) ** 2).sum(-1)); rank = lambda v: v.argsort(-1).argsort(-1).astype(float)
B = R.nll(ref); worst = max(abs(X[m][l, "Q4_K_M"][:, 2].sum() / B[m, "ntrex", l][0] - 1) for m in ms for l in AL); bad = [(m, l) for m in ms for l in AL if not kl(m, l, "Q8_0", one)[0] < kl(m, l, "Q4_K_M", one)[0] < kl(m, l, "Q2_K", one)[0]]
print(f"gates: NLL against Hugging Face within {100 * worst:.3f} %; order Q8_0 < Q4_K_M < Q2_K broken in {bad}")
c = np.array([dc(m, one)[0] for m in ms]); cb = np.stack([dc(m, W) for m in ms]); ev = (np.arange(32) % 2 == 0)[None].astype(float); od = 1 - ev; P = {}
for f in F:
    g = np.array([dg(m, f, one)[0] for m in ms]); r = cor(g, c); rb = cor(np.stack([dg(m, f, W) for m in ms]), cb); lo, hi = q(np.take_along_axis(rb, pick, 0).mean(0)); P[f] = (g, r, lo, hi)
    print(f"{f:7s} mean r {r.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] level {g.mean():+.3f} below zero {(g < 0).sum()} of 42 |", " ".join(f"{m[:8]} {v:+.2f}" for m, v in zip(ms, r)))
g, r, lo, hi = P["Q4_K_M"]; rho = cor(rank(g), rank(c)); two = np.array([(cor(dg(m, "Q4_K_M", ev), dc(m, od))[0] + cor(dg(m, "Q4_K_M", od), dc(m, ev))[0]) / 2 for m in ms])
C = {l: float(np.sum(v)) for l, v in json.loads(git("show", f"{ref}:results/2026-12-22_support/ids_meta.json"))["chars"]["ntrex"].items()}; f_ = lambda j: np.array([[np.log(B[m, "ntrex", k][j] / C[k] / (B[m, "ntrex", "eng"][j] / C["eng"])) for k in K] for m in ms]); R.NB = 2000; p = R.fit(g, f_(0), f_(1), fam)["plain"]
ok = lo > .5 and (rho > 0).sum() >= 5 and p["lo"] > 0 and all(v > 0 for v in p["without_family"].values()) and two.mean() > .5
print(f"\nQ4_K_M: rank correlation positive in {(rho > 0).sum()} of 6; different windows {two.mean():+.3f}; slope {p['coef']:+.2f} [{p['lo']:+.2f}, {p['hi']:+.2f}], without a family {min(p['without_family'].values()):.2f} to {max(p['without_family'].values()):.2f}\nRULE:", "refuted" if hi < .5 or p["hi"] * np.log(2) < .05 else "confirmed" if ok else "undetermined")
i = ms.index(next(m for m in ms if "tinyllama" in m)); k = [j for j, l in enumerate(G) if l != "EL"]; print(f"TinyLlama without Greek {cor(g[i][k], c[i][k]):+.2f}; mean of six without Greek {np.mean([cor(a[k], b[k]) for a, b in zip(g, c)]):+.3f}")
z = np.arctanh(r); h = 2.571 * z.std(ddof=1) / 6 ** .5; print(f"Fisher z, t interval over models {np.tanh(z.mean()):.3f} [{np.tanh(z.mean() - h):.3f}, {np.tanh(z.mean() + h):.3f}]; format of one model against the cache of others {np.mean([cor(g[a], c[b]) for a in range(6) for b in range(6) if a != b]):+.3f}")
for m, v in zip(ms, g): print(f"  {m[:22]:22s}", " ".join(f"{l} {x:+.2f}" for l, x in zip(G, v)))
for f in F:   # same text: KL summed over the parallel windows, against English
    t = np.array([[np.log(X[m][k, f][:, 1].sum() / X[m]["eng", f][:, 1].sum()) for k in K] for m in ms]); b = q(t.mean(1)[rng.integers(0, 6, (10000, 6))].mean(1)); print(f"same text, {f:7s} KL against English x{np.exp(t.mean()):.2f} [{np.exp(b[0]):.2f}, {np.exp(b[1]):.2f}], UK x{np.exp(t[:, G.index('UK')].mean()):.2f}, below 1 in {(t < 0).sum()} of 42")
P2 = R.noise(ref); ns = np.array([[.5 * np.log2((1 - P2[m, "ntrex", k]) / (1 - P2[m, "ntrex", "eng"])) for k in K] for m in ms])  # output sensitivity, no window noise
rn = cor(ns, c); d = cor(np.stack([dg(m, "Q4_K_M", W) for m in ms]), cb) - np.stack([cor(ns[i][None], cb[i]) for i in range(6)]); lo, hi = q(np.take_along_axis(d, pick, 0).mean(0))
print(f"order beyond output sensitivity: r(noise, cache) {rn.mean():+.3f}; r(Q4_K_M, cache) minus it {(r - rn).mean():+.3f} [{lo:+.3f}, {hi:+.3f}] |", " ".join(f"{m[:8]} {v:+.2f}" for m, v in zip(ms, r - rn)))
D0 = "results/2026-12-22_req/core_3"; CO = "origin/claude/2026-12-19-colab"; WT = {}
for f in git("ls-tree", "-r", "--name-only", CO, D0).split():
    if f.endswith(".csv"):
        m = S.norm(json.loads(git("show", f"{CO}:{f.rsplit('/', 1)[0]}/meta.json"))["repo"])
        for x in csv.DictReader(io.StringIO(git("show", f"{CO}:{f}"))):
            if x["scheme"] == "w16": WT[m, x["lang"]] = WT.get((m, x["lang"]), 0) + float(x["kl_sum"])
print("\nTABLE 1, same text, KL (sum over the parallel windows) against English = 1; geometric mean of seven languages | r against the cache")
col = [("tokens", lambda m, l: B[m, "ntrex", l][1]), ("cache, 16 levels", lambda m, l: M[m]["T"]["ntrex", l, 16][:, 1].sum()), ("weights, 16 levels", lambda m, l: WT[m, l]), ("Q4_K_M", lambda m, l: X[m][l, "Q4_K_M"][:, 1].sum())]
V = {n: np.array([[np.log(f(m, k) / f(m, "eng")) for k in K] for m in ms]) for n, f in col}
for i, m in enumerate(ms): print(f"  {m[:22]:22s}", " | ".join(f"{n} x{np.exp(v[i].mean()):.2f}" for n, v in V.items()), f"| r {r[i]:+.2f}")
ii = rng.integers(0, 6, (10000, 6))
for n, v in V.items(): b = np.exp(q(v.mean(1)[ii].mean(1))); print(f"  six models, {n:18s} x{np.exp(v.mean()):.2f} [{b[0]:.2f}, {b[1]:.2f}]; UK x{np.exp(v[:, G.index('UK')].mean()):.2f}; below 1 in {(v < 0).sum()} of 42")
print("\nmargin of the rule, Q4_K_M: mean r without one model or one language [lower limit above 0.5 needed]")
Wg = np.stack([dg(m, "Q4_K_M", W) for m in ms])
def lim(rows, cols):
    b = cor(Wg[rows][:, :, cols], cb[rows][:, :, cols]); pk = np.random.default_rng(1).integers(0, len(rows), (len(rows), 4000)); return cor(g[rows][:, cols], c[rows][:, cols]).mean(), *q(np.take_along_axis(b, pk, 0).mean(0))
for i, m in enumerate(ms): print("  without", m[:14], "{:+.2f} [{:+.2f}, {:+.2f}]".format(*lim([j for j in range(6) if j != i], list(range(7)))))
for i, l in enumerate(G): print("  without", l, "{:+.2f} [{:+.2f}, {:+.2f}]".format(*lim(list(range(6)), [j for j in range(7) if j != i])))
print("rank correlation by model", rho.round(2), "| share of ln KL explained by tokens alone, table 1:", " ".join(f"{n} {V['tokens'].mean() / v.mean():.2f}" for n, v in V.items() if n != "tokens"))
