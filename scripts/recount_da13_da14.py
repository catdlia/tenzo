#!/usr/bin/env python3
"""Own recount of D-A13 (fourth sibling base Llama-2-7B; Bulgarian as third language on Mistral-7B) and D-A14 (second German adaptation, Occiglot). Rules: PLAN.md 17 and 18 with amendments, before the data.
The scripts of core, agy and ds were not opened. Window sums only; bootstrap over windows shared by all models and languages.
    python3 scripts/recount_da13_da14.py > results/paper/recount_da13_da14.txt"""
import itertools, numpy as np, sibling_table as T
from recount_bits import crossing
from sibling_table import cache, weights, B, G, S, LV, CODE
C, W13, W7 = (B, f"{S}/data"), (B, f"{S}/wq_da13"), (G, "results/2026-12-23_big/wq_7b")
ci = lambda v: np.nanpercentile(v[1:], [2.5, 97.5]); q = lambda v: f"{v[0]:+.3f} [{ci(v)[0]:+.3f}, {ci(v)[1]:+.3f}]"
def draws(seed, wins=range(32), n=10000): w = np.array(list(wins)); r = np.random.default_rng(seed); return np.vstack([w, w[r.integers(0, len(w), (n, len(w)))]]) if len(w) == 32 else np.concatenate([w[None], w[r.integers(0, len(w), (n, len(w)))]])
def lk(t, l, x, ix, text=False): return np.log(t[l, x][ix, 1].sum(1) / (1 if text else t[l, x][ix, 0].sum(1)))
full = lambda t, l: all((l, x) in t and np.isfinite(t[l, x]).all() for x in LV)
def sur(t, ix, text=False): return {l: crossing(np.log2(LV), np.stack([lk(t, l, x, ix, text) for x in LV], 1), lk(t, "eng", 16, ix, text))[0] - 4 for l in CODE if l != "eng" and full(t, l)}
def raw(t, ix, text=False): return {l: lk(t, l, 16, ix, text) / np.log(4) for l in CODE if full(t, l)}
def gate(name, ts):
    for m, t in ts.items():
        for l in {k[0] for k in t}:
            if full(t, l): y = [t[l, x][:, 1].sum() for x in LV]; assert all(a > b for a, b in zip(y, y[1:])), (name, m, l)
def rule(x, y): m = (x + y) / 2; return "not repeated" if ci(m)[1] < .12 else "REPEATED" if min(ci(x)[0], ci(y)[0]) > 0 else "undetermined"
def pair(name, a, la, b, lb, ix, text=False):
    A, Z = sur(a, ix, text), sur(b, ix, text); x, y = Z[la] - A[la], A[lb] - Z[lb]; m = (x + y) / 2; r, s = raw(a, ix, text), raw(b, ix, text); p, g = s[la] - r[la], r[lb] - s[lb]
    print(f"  {name}{' same text' if text else ' per token'}: {CODE[la]} {q(x)} | {CODE[lb]} {q(y)} | mean {q(m)} | {rule(x, y)} || no English: {q(p)} {q(g)} mean {q((p + g) / 2)}")
    o = [l for l in A if l in Z and l not in (la, lb)]
    if o: print("    untaught, second minus first:", " ".join(f"{CODE[l]} {q(Z[l] - A[l])}" for l in o))
    if len(o) > 1:
        c = {(i, j): abs((Z[i] - A[i]) - (Z[j] - A[j])) / 2 for i, j in itertools.combinations(o, 2)}; k = max(c, key=lambda e: c[e][0]); top = np.max(list(c.values()), 0)
        print(f"    placebo, largest of {len(c)}: {CODE[k[0]]}-{CODE[k[1]]} {c[k][0]:.3f}; effect minus the largest {q(m - top)}; effect above it in {(m[1:] > top[1:]).mean():.3f}")
        n = np.mean([Z[l] - A[l] for l in o], 0); print(f"    against the mean of untaught: {CODE[la]} {q(x - n)} | {CODE[lb]} {q(y + n)}")
    return m
def pays(name, base, a, la, b, lb, ix):
    for k, f in (("no English", raw), ("anchored", sur)):
        x, y, z = f(base, ix), f(a, ix), f(b, ix); own = [x[la] - y[la], x[lb] - z[lb]]; rise = [y[lb] - x[lb], z[la] - x[la]]; o, r = np.mean(own, 0), np.mean(rise, 0)
        print(f"  {name}, {k}: own fall {CODE[la]} {q(own[0])} {CODE[lb]} {q(own[1])} mean {q(o)} | rise in the sibling {CODE[lb]} {q(rise[0])} {CODE[la]} {q(rise[1])} mean {q(r)} | rise minus fall {q(r - o)}")
        if k == "no English": print("    others against the base, first/second:", " ".join(f"{CODE[l]} {(y[l] - x[l])[0]:+.2f}/{(z[l] - x[l])[0]:+.2f}" for l in x if l not in (la, lb)))
ix = draws(0)
for c in ("ntrex", "wmt24pp"):
    M = {m: cache(C, m, c) for m in ("llama-2-7b", "qra-7b", "leolm-llama2-7b", "mistral-7b", "bielik-7b", "leolm-7b", "occiglot-7b", "bggpt-7b")}; gate(c, M)
    for a, b in (("qra-7b", "leolm-llama2-7b"), ("bielik-7b", "occiglot-7b"), ("leolm-7b", "occiglot-7b")): assert all((M[a][l, 16][:, 0] == M[b][l, 16][:, 0]).all() for l in CODE if full(M[a], l) and full(M[b], l)), (a, b)
    print(f"== cache {c}: KL falls with levels, token counts equal inside pairs"); q7, l2 = M["qra-7b"], M["leolm-llama2-7b"]
    pair("Llama-2 Qra / LeoLM", q7, "pol", l2, "deu", ix)
    lows = []
    for s in range(1, 21): j = draws(s); lows.append(ci(sur(l2, j)["pol"] - sur(q7, j)["pol"])[0])
    print(f"    Polish, lower limit over 20 other seeds: {min(lows):+.4f} to {max(lows):+.4f}")
    if c == "ntrex":
        for w in (range(23), range(23, 32), range(26, 32)): pair(f"Llama-2, windows {w[0]}-{w[-1]}", q7, "pol", l2, "deu", draws(0, w))
    pays("Llama-2", M["llama-2-7b"], q7, "pol", l2, "deu", ix)
    m1 = pair("Mistral Bielik / LeoLM (M1)", M["bielik-7b"], "pol", M["leolm-7b"], "deu", ix); m2 = pair("Mistral Bielik / Occiglot (M2)", M["bielik-7b"], "pol", M["occiglot-7b"], "deu", ix); m0 = m2 - m1; sh = np.abs(m0) / m1; lo, hi = ci(m0); quarter = m1[0] / 4
    print(f"    M0 = M2 - M1 {q(m0)}; share of M1 {q(sh)}; {'small' if -quarter < lo and hi < quarter else 'moderate' if -.45 < lo and hi < .45 else 'other'}")
    A, Z = raw(M["leolm-7b"], ix), raw(M["occiglot-7b"], ix); print("    Occiglot minus LeoLM, no English:", " ".join(f"{CODE[l]} {q(Z[l] - A[l])}" for l in A if l in Z))
    pays("Mistral Bielik/Occiglot", M["mistral-7b"], M["bielik-7b"], "pol", M["occiglot-7b"], "deu", ix)
    for n, l in (("bielik-7b", "pol"), ("leolm-7b", "deu")):
        for text in (True, False): pair(f"Mistral BgGPT / {n}", M["bggpt-7b"], "bul", M[n], l, ix, text)
print("== weights ntrex"); w = {m: weights(W13, m) for m in ("qra-7b", "leolm-llama2-7b", "bggpt-7b", "bielik-7b", "leolm-7b")}; gate("w", w)
pair("Llama-2 Qra / LeoLM", w["qra-7b"], "pol", w["leolm-llama2-7b"], "deu", ix)
for n, l in (("bielik-7b", "pol"), ("leolm-7b", "deu")):
    t = weights(W7, n); t.update({k: v for k, v in w[n].items() if k[0] == "bul"}); same = [k for k in w[n] if k in weights(W7, n) and k[0] != "bul"]
    for text in (True, False): pair(f"Mistral BgGPT / {n}", w["bggpt-7b"], "bul", t, l, ix, text)
