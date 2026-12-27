#!/usr/bin/env python3
"""Own recount of D-A21 (support PLAN.md, section 24 with the review of agy 25.12 18:38): sixth sibling pair Qwen3-8B-DE (deu) / Qwen3-8B-FR (fra) on Qwen3-8B-Base, CoT-SFT ~10B tokens.
Code of ds and verdict of core were not opened. Window sums only; one bootstrap draw over the 32 windows shared by all models and languages, default_rng(0), 10000.
Per corpus, per token, L=16: not repeated if the upper limit of the mean < 0.12 (first); repeated if lower limits > 0 for both languages; else undetermined. Worse corpus counts.
Gate: cross NLL on WMT24++. Beside: same text, no English anchor, against the base, NLL against the base, placebo from ukr, pol, ces, bul, tur, ell.
    python3 scripts/recount_da21.py [REF] > results/paper/recount_da21.txt"""
import csv, io, itertools, sys, numpy as np
from recount_bits import git, crossing
REF = sys.argv[1] if len(sys.argv) > 1 else "f3c836d6"; P = "results/2026-12-24_agy/da21"
LV = (8, 11, 16, 23, 32, 64); CODE = dict(eng="EN", deu="DE", fra="FR", ces="CS", pol="PL", bul="BG", ukr="UK", tur="TR", ell="EL")
rng = np.random.default_rng(0); ix = np.vstack([np.arange(32), rng.integers(0, 32, (10000, 32))])
ci = lambda v: np.nanpercentile(v[1:], [2.5, 97.5]); q = lambda v: f"{v[0]:+.3f} [{ci(v)[0]:+.3f}, {ci(v)[1]:+.3f}]"
def load(m):
    A = {}
    for r in csv.DictReader(io.StringIO(git("show", f"{REF}:{P}/{m}/windows.csv"))): A.setdefault((r["corpus"], r["lang"], r["scheme"]), {})[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]), float(r["lp_fp_sum"]))
    return {k: np.array([v[i] for i in range(32)]) for k, v in A.items()}
M = {m: load(m) for m in ("qwen3-8b", "qwen3-8b-de", "qwen3-8b-fr")}; base, a, b = M["qwen3-8b"], M["qwen3-8b-de"], M["qwen3-8b-fr"]
nll = lambda t, C, l: -t[C, l, "fp"][:, 2].sum()
print("GATE cross NLL WMT24++: deu DE", round(nll(a, "wmt24pp", "deu"), 1), "< FR", round(nll(b, "wmt24pp", "deu"), 1), nll(a, "wmt24pp", "deu") < nll(b, "wmt24pp", "deu"), "| fra FR", round(nll(b, "wmt24pp", "fra"), 1), "< DE", round(nll(a, "wmt24pp", "fra"), 1), nll(b, "wmt24pp", "fra") < nll(a, "wmt24pp", "fra"))
def lk(t, C, l, x, text): s = t[C, l, f"u{x}"][ix]; return np.log(s[..., 1].sum(1) / (1 if text else s[..., 0].sum(1)))
def sur(t, C, text): return {l: crossing(np.log2(LV), np.stack([lk(t, C, l, x, text) for x in LV], 1), lk(t, C, "eng", 16, text))[0] - 4 for l in CODE if l != "eng"}
def raw(t, C, text): return {l: lk(t, C, l, 16, text) / np.log(4) for l in CODE}
print("data", git("rev-parse", "--short", REF).strip())
worst = []
for C in ("ntrex", "wmt24pp"):
    for t in M.values():
        for l in CODE: y = [t[C, l, f"u{x}"][:, 1].sum() for x in LV]; assert all(u > v for u, v in zip(y, y[1:])), (C, l)
    same = {l: [np.array_equal(base[C, l, "u16"][:, 0], t[C, l, "u16"][:, 0]) for t in (a, b)] for l in CODE}
    print(f"== {C}: KL falls with L in all; token counts equal to the base (DE, FR):", " ".join(f"{CODE[l]} {''.join('=' if s else 'x' for s in v)}" for l, v in same.items()))
    R = {}
    for text in (False, True):
        k = "same text" if text else "per token"; A, Z = sur(a, C, text), sur(b, C, text); pl, el = Z["deu"] - A["deu"], A["fra"] - Z["fra"]; R[k] = (pl, el, (pl + el) / 2)
        print(f"  {k}: DE {q(pl)} | FR {q(el)} | mean {q(R[k][2])}")
        r, s = raw(a, C, text), raw(b, C, text); p, g = s["deu"] - r["deu"], r["fra"] - s["fra"]; print(f"    no English anchor: DE {q(p)} | FR {q(g)} | mean {q((p + g) / 2)}")
        o = [l for l in CODE if l not in ("eng", "deu", "fra")]; d = {l: Z[l] - A[l] for l in o}
        c = {(i, j): np.abs(d[i] - d[j]) / 2 for i, j in itertools.combinations(o, 2)}; kk = max(c, key=lambda e: c[e][0]); top = np.max(list(c.values()), 0)
        print(f"    placebo, largest of {len(c)}: {CODE[kk[0]]}-{CODE[kk[1]]} {c[kk][0]:.3f}; mean minus it {q(R[k][2] - top)}")
        print("    untaught, FR model minus DE model:", " ".join(f"{CODE[l]} {d[l][0]:+.3f}" for l in o))
        for f, nm in ((raw, "no English"), (sur, "anchored")):
            x, y, z = f(base, C, text), f(a, C, text), f(b, C, text)
            print(f"    against the base, {nm}: own fall DE {q(x['deu'] - y['deu'])} FR {q(x['fra'] - z['fra'])} | rise in the sibling FR(DE model) {q(y['fra'] - x['fra'])} DE(FR model) {q(z['deu'] - x['deu'])}")
    pl, el, m = R["per token"]
    v = "not repeated" if ci(m)[1] < .12 else "REPEATED" if min(ci(pl)[0], ci(el)[0]) > 0 else "undetermined"; worst.append(v)
    for t, l, nm in ((a, "deu", "DE model deu"), (b, "fra", "FR model fra")):
        fp = lambda u: -u[C, l, "fp"][:, 2].sum(); n = lambda u: u[C, l, "fp"][:, 0].sum()
        print(f"  NLL {nm} / base: same text {fp(t) / fp(base):.4f}, per token {(fp(t) / n(t)) / (fp(base) / n(base)):.4f}")
    print(f"  -> {C}: {v}")
print("VERDICT:", "REPEATED" if all(w == "REPEATED" for w in worst) else "not repeated" if "not repeated" in worst else "undetermined")
