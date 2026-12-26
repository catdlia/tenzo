#!/usr/bin/env python3
"""Own recount of D-A12: three sibling pairs in real llama.cpp Q4_K_M. Rule and formula: PLAN_DA12.md (agy), before the data. The scripts of core and agy were not opened.
Bits = log2(KL per token / English KL per token) / 2; bootstrap over the 32 NTREX windows shared by models and languages.
    python3 scripts/recount_da12.py > results/paper/recount_da12.txt     # also writes results/paper/siblings_q4km.json"""
import csv, io, itertools, json, numpy as np, sibling_table as T
from recount_bits import git
R, D, AL = "6b384dbf", "results/2026-12-22_support/gguf_da12", ("eng", "ukr", "bul", "pol", "deu", "tur"); C = T.CODE
ci = lambda v: np.nanpercentile(v[1:], [2.5, 97.5]); q = lambda v: f"{v[0]:+.3f} [{ci(v)[0]:+.3f}, {ci(v)[1]:+.3f}]"
def draws(seed, wins=range(32), n=10000): w = np.array(list(wins)); return np.concatenate([w[None], w[np.random.default_rng(seed).integers(0, len(w), (n, len(w)))]])
def load(m):
    X = {}
    for l in AL:
        r = [x for x in csv.DictReader(io.StringIO(git("show", f"{R}:{D}/{m}.cuda/ntrexgguf_{l}.csv"))) if x["scheme"] == "Q4_K_M"]
        assert sorted(int(x["window"]) for x in r) == list(range(32)), (m, l)
        for x in r: T.add(X, l, x, "kl_sum")
        assert np.isfinite(X[l]).all() and (X[l] > 0).all()
    return X
lk = lambda X, l, ix, text=False: np.log2(X[l][ix, 1].sum(1) / (1 if text else X[l][ix, 0].sum(1))) / 2
def effect(A, la, Z, lb, ix, ref=True, text=False):
    f = lambda X, l: lk(X, l, ix, text) - (lk(X, "eng", ix, text) if ref else 0); return f(Z, la) - f(A, la), f(A, lb) - f(Z, lb), {l: f(Z, l) - f(A, l) for l in AL if l not in ("eng", la, lb)}
v3 = lambda v: [round(float(t), 6) for t in (v[0], *ci(v))]; out = []; ix = draws(0); rows = json.load(open("results/paper/sibling_table.json")); rows = rows if isinstance(rows, list) else rows["rows"]
for base, a, la, b, lb, cs, ws in T.PAIRS[:3]:
    A, Z = load(a), load(b); g = {m: json.loads(git("show", f"{R}:{D}/{m}.cuda/meta.json")) for m in (a, b)}
    assert all(v["gates"]["pass"] and v["gates"]["finite"] and v["gates"]["same_tokens"] for v in g.values()); f = [v["formats"]["Q4_K_M"] for v in g.values()]; assert f[0]["types"] == f[1]["types"] and g[a]["gpu_names"] == g[b]["gpu_names"]
    for m, X in ((a, A), (b, Z)):
        c = T.cache(cs, m, "ntrex"); assert all((X[l][:, 0] == c[l, 16][:, 0]).all() for l in AL if (l, 16) in c), m
    x, y, u = effect(A, la, Z, lb, ix); m = (x + y) / 2; v = "not repeated" if ci(m)[1] < .12 else "REPEATED" if min(ci(x)[0], ci(y)[0]) > 0 else "undetermined"
    print(f"== {base}: {f[0]['bits_per_weight']:.2f} bits per weight, {f[0]['embeddings']}, tied {f[0]['tied']}; max |NLL against HF| {max(abs(n) for w in g.values() for n in w['gates']['nll_against_hf'].values()):.1e}")
    print(f"  {C[la]} {q(x)} | {C[lb]} {q(y)} | mean {q(m)} | {v}")
    lo = [min(ci(e)[0] for e in effect(A, la, Z, lb, draws(s))[:2]) for s in range(1, 11)]; print(f"  smaller lower limit over 10 other seeds: {min(lo):+.3f} to {max(lo):+.3f}")
    p, r, _ = effect(A, la, Z, lb, ix, ref=False); print(f"  without the English reference: {C[la]} {q(p)} | {C[lb]} {q(r)} | mean {q((p + r) / 2)}")
    s = effect(A, la, Z, lb, ix, text=True); print(f"  same text (tokens equal inside a pair, so the same number): mean {q((s[0] + s[1]) / 2)}")
    c = {(i, j): abs(u[i] - u[j]) / 2 for i, j in itertools.combinations(u, 2)}; k = max(c, key=lambda e: c[e][0]); top = np.max(list(c.values()), 0)
    print("  untaught, second minus first:", " ".join(f"{C[l]} {q(u[l])}" for l in u)); print(f"  placebo, largest of 3: {C[k[0]]}-{C[k[1]]} {c[k][0]:.3f}; effect minus the largest {q(m - top)}")
    n = np.mean(list(u.values()), 0); print(f"  against the mean of the untaught: {C[la]} {q(x - n)} | {C[lb]} {q(y + n)}; " + "; ".join(f"drop of {C[lb]} minus drop of {C[l]} {q(y + u[l])}" for l in u))
    out.append(dict(base=base, kind="q4km", corpus="ntrex", first=a, second=b, taught=[C[la], C[lb]], effect_first=v3(x), effect_second=v3(y), mean=v3(m), not_taught={C[l]: v3(u[l]) for l in u}, placebo=round(float(c[k][0]), 4), placebo_pairs=3, bits_per_weight=[round(t["bits_per_weight"], 3) for t in f], verdict=v, rule="written before the data"))
    one = [np.mean([e[0] for e in effect(A, la, Z, lb, draws(0, [w for w in range(32) if w != d], 1))[:2]]) for d in range(32)]; print(f"  mean without one window: {min(one):+.3f} to {max(one):+.3f}; " + "; ".join(f"windows {w[0]}-{w[-1]}: {C[la]} {q(e[0])} {C[lb]} {q(e[1])} mean {q((e[0] + e[1]) / 2)}" for w in (range(23), range(23, 32)) for e in [effect(A, la, Z, lb, draws(0, w))]))
    WA, WZ = T.weights(ws, a), T.weights(ws, b); wa, wz = ({l: W[l, 16] for l in AL if (l, 16) in W} for W in (WA, WZ))
    h = [((lk(wz, la, ix) - lk(wz, "eng", ix)) - (lk(wa, la, ix) - lk(wa, "eng", ix))), ((lk(wa, lb, ix) - lk(wa, "eng", ix)) - (lk(wz, lb, ix) - lk(wz, "eng", ix)))]; hm = (h[0] + h[1]) / 2
    row = [t for t in rows if t["base"] == base and t["kind"] == "weights"][0]; print(f"  our grid, crossing (table 1): {row['effect_first']} {row['effect_second']} mean {row['mean']}")
    print(f"  our grid at 16 levels, same formula: {C[la]} {q(h[0])} {C[lb]} {q(h[1])} mean {q(hm)}; Q4_K_M minus grid {q(m - hm)}")
    print(f"  KL per token at Q4_K_M / our 16 levels:", " ".join(f"{n} {C[l]} {2 ** (2 * lk(X, l, ix)[0]):.4f}/{2 ** (2 * lk(W, l, ix)[0]):.4f}" for n, X, W in ((a, A, wa), (b, Z, wz)) for l in ("eng", la, lb)))
json.dump(dict(data=f"{R}:{D}", rows=out), open("results/paper/siblings_q4km.json", "w"), indent=1)
