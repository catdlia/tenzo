#!/usr/bin/env python3
"""Own recount of D-A20 (support PLAN.md, section 23 as amended by agy 25.12 16:44): fifth sibling pair PLLuM-8B (PL) / Krikri-8B (EL) on Llama-3.1-8B.
Code of ds and verdict of core were not opened. Window sums only; one bootstrap draw over the 32 windows shared by all models and languages, default_rng(0), 10000.
Per corpus, L=16 anchor: not repeated if the upper limit of the per-token mean < 0.12 (first); repeated if lower limits > 0 for PL per token, EL same text and EL per token; else undetermined.
Worse corpus counts. Beside: EL token bonus, against the base, no English anchor, placebo (largest contrast of two untaught languages), NLL of the taught language against the base.
    python3 scripts/recount_da20.py [REF] > results/paper/recount_da20.txt"""
import csv, io, itertools, sys, numpy as np
from recount_bits import git, crossing
REF = sys.argv[1] if len(sys.argv) > 1 else "63f12980"; P = "results/2026-12-24_agy/da20"
LV = (8, 11, 16, 23, 32, 64); CODE = dict(eng="EN", deu="DE", ces="CS", pol="PL", bul="BG", ukr="UK", tur="TR", ell="EL")
rng = np.random.default_rng(0); ix = np.vstack([np.arange(32), rng.integers(0, 32, (10000, 32))])
ci = lambda v: np.nanpercentile(v[1:], [2.5, 97.5]); q = lambda v: f"{v[0]:+.3f} [{ci(v)[0]:+.3f}, {ci(v)[1]:+.3f}]"
def load(m):
    A = {}
    for r in csv.DictReader(io.StringIO(git("show", f"{REF}:{P}/{m}/windows.csv"))): A.setdefault((r["corpus"], r["lang"], r["scheme"]), {})[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]), float(r["lp_fp_sum"]))
    return {k: np.array([v[i] for i in range(32)]) for k, v in A.items()}
M = {m: load(m) for m in ("llama-3.1-8b", "pllum-8b", "krikri-8b")}; base, a, b = M["llama-3.1-8b"], M["pllum-8b"], M["krikri-8b"]
def lk(t, C, l, x, text): s = t[C, l, f"u{x}"][ix]; return np.log(s[..., 1].sum(1) / (1 if text else s[..., 0].sum(1)))
def sur(t, C, text): return {l: crossing(np.log2(LV), np.stack([lk(t, C, l, x, text) for x in LV], 1), lk(t, C, "eng", 16, text))[0] - 4 for l in CODE if l != "eng"}
def raw(t, C, text): return {l: lk(t, C, l, 16, text) / np.log(4) for l in CODE}
print("data", git("rev-parse", "--short", REF).strip())
worst = []
for C in ("ntrex", "wmt24pp"):
    for t in M.values():
        for l in CODE: y = [t[C, l, f"u{x}"][:, 1].sum() for x in LV]; assert all(u > v for u, v in zip(y, y[1:])), (C, l)
    same = {l: [np.array_equal(base[C, l, "u16"][:, 0], t[C, l, "u16"][:, 0]) for t in (a, b)] for l in CODE}
    print(f"== {C}: KL falls with L in all; token counts equal to the base (PLLuM, Krikri):", " ".join(f"{CODE[l]} {''.join('=' if s else 'x' for s in v)}" for l, v in same.items()))
    R = {}
    for text in (False, True):
        k = "same text" if text else "per token"; A, Z = sur(a, C, text), sur(b, C, text); pl, el = Z["pol"] - A["pol"], A["ell"] - Z["ell"]; R[k] = (pl, el, (pl + el) / 2)
        print(f"  {k}: PL {q(pl)} | EL {q(el)} | mean {q(R[k][2])}")
        r, s = raw(a, C, text), raw(b, C, text); p, g = s["pol"] - r["pol"], r["ell"] - s["ell"]; print(f"    no English anchor: PL {q(p)} | EL {q(g)} | mean {q((p + g) / 2)}")
        o = [l for l in CODE if l not in ("eng", "pol", "ell")]; d = {l: Z[l] - A[l] for l in o}
        c = {(i, j): np.abs(d[i] - d[j]) / 2 for i, j in itertools.combinations(o, 2)}; kk = max(c, key=lambda e: c[e][0]); top = np.max(list(c.values()), 0)
        print(f"    placebo, largest of {len(c)}: {CODE[kk[0]]}-{CODE[kk[1]]} {c[kk][0]:.3f}; mean minus it {q(R[k][2] - top)}")
        print("    untaught, Krikri minus PLLuM:", " ".join(f"{CODE[l]} {d[l][0]:+.3f}" for l in o))
        for f, nm in ((raw, "no English"), (sur, "anchored")):
            x, y, z = f(base, C, text), f(a, C, text), f(b, C, text)
            print(f"    against the base, {nm}: own fall PL {q(x['pol'] - y['pol'])} EL {q(x['ell'] - z['ell'])} | rise in the sibling EL(PLLuM) {q(y['ell'] - x['ell'])} PL(Krikri) {q(z['pol'] - x['pol'])}")
    pl, el, m = R["per token"]; els = R["same text"][1]
    v = "not repeated" if ci(m)[1] < .12 else "REPEATED" if min(ci(pl)[0], ci(els)[0], ci(el)[0]) > 0 else "undetermined"; worst.append(v)
    nb, nk = base[C, "ell", "u16"][:, 0].sum(), b[C, "ell", "u16"][:, 0].sum()
    print(f"  EL tokens Krikri / base {nk / nb:.4f}; bonus 0.5*log2(base/Krikri) {0.5 * np.log2(nb / nk):.4f}; same text minus per token EL {els[0] - el[0]:+.4f}")
    for t, l, nm in ((a, "pol", "PLLuM PL"), (b, "ell", "Krikri EL")):
        fp = lambda u: -u[C, l, "fp"][:, 2].sum(); n = lambda u: u[C, l, "fp"][:, 0].sum()
        print(f"  NLL {nm} / base: same text {fp(t) / fp(base):.4f}, per token {(fp(t) / n(t)) / (fp(base) / n(base)):.4f}")
    print(f"  -> {C}: {v}")
print("VERDICT:", "REPEATED" if all(w == "REPEATED" for w in worst) else "not repeated" if "not repeated" in worst else "undetermined")
