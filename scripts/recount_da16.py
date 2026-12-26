#!/usr/bin/env python3
"""Own recount of D-A16, first base (Llama-3.2-1B; UK-1, UK-2, BG-1, BG-2; 100M tokens), from the raw windows.csv of the cloud branch. bits_da16.py was not opened.
Rule (support PLAN.md, section 20 and the amendment of 25.12 02:42), for each corpus and for the weights; the worse corpus counts:
  delta = bits above 4 at which the language has the KL per token English has at 16 levels (sibling measure, section 15);
  E = mean of the four cross contrasts UK-i against BG-j, each the mean of [UK cheaper in UK-i] and [BG cheaper in BG-j];
  N = the same formula within one language (UK-1/UK-2, BG-1/BG-2); recipe spread = max|N|;
  repeated: lower limit > 0 for both languages and lower limit of (E - max|N|) > 0; not repeated: upper limit of E < 0.12 (checked first); else undetermined.
Paired bootstrap over the 32 windows, default_rng(0), 10000.
    python3 scripts/recount_da16.py [git ref]"""
import csv, io, sys, numpy as np
from recount_bits import git, crossing
REF = sys.argv[1] if len(sys.argv) > 1 else "4c92d71e"; D = "results/2026-12-22_req/core_da16/measure/main"; LV = (8, 11, 16, 23, 32, 64); RUNS = ("base", "UK-1", "UK-2", "BG-1", "BG-2")
rng = np.random.default_rng(0); ix = np.vstack([np.arange(32), rng.integers(0, 32, (10000, 32))])
q = lambda v: f"{v[0]:+.3f} [{np.nanpercentile(v[1:], 2.5):+.3f}, {np.nanpercentile(v[1:], 97.5):+.3f}]"; lo = lambda v: np.nanpercentile(v[1:], 2.5); hi = lambda v: np.nanpercentile(v[1:], 97.5)
print("ref", git("rev-parse", "--short", REF).strip())
def read(run, wq):
    A = {}
    for r in csv.DictReader(io.StringIO(git("show", f"{REF}:{D}/{run}{'_wq' if wq else ''}/windows.csv"))):
        A.setdefault((r["corpus"].replace("wq", ""), r["lang"], r["scheme"]), {})[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]), float(r["lp_fp_sum"]))
    return {k: np.array([v[i] for i in range(32)]) for k, v in A.items() if len(v) == 32}
for stage, wq, corpora in (("cache", 0, ("ntrex", "wmt24pp")), ("weights", 1, ("ntrex",))):
    R = {m: read(m, wq) for m in RUNS}; s = "w" if wq else "u"
    for C in corpora:
        n0 = {l: R["base"][C, l, "fp"][:, 0] for l in ("eng", "ukr", "bul")}
        assert all(np.array_equal(R[m][C, l, "fp"][:, 0], n0[l]) for m in RUNS for l in n0), "tokens differ"
        X, K = {}, {}
        for m in RUNS:
            f = lambda l, x: np.log(R[m][C, l, f"{s}{x}"][ix, 1].sum(1) / R[m][C, l, f"{s}{x}"][ix, 0].sum(1)); e = f("eng", 16)
            for l in ("ukr", "bul"):
                X[m, l] = crossing(np.log2(LV), np.stack([f(l, x) for x in LV], 1), e)[0] - 4; K[m, l] = f(l, 16) / np.log(4)
            K[m, "eng"] = e / np.log(4)
        pair = lambda S, a, b: ((S[b, "ukr"] - S[a, "ukr"]), (S[a, "bul"] - S[b, "bul"]))  # a taught UK-like side, b the other
        cr = [pair(X, u, b) for u in ("UK-1", "UK-2") for b in ("BG-1", "BG-2")]; uk = np.mean([c[0] for c in cr], 0); bg = np.mean([c[1] for c in cr], 0); E = (uk + bg) / 2
        N1 = np.mean(pair(X, "UK-1", "UK-2"), 0); N2 = np.mean(pair(X, "BG-2", "BG-1"), 0); Nmax = np.maximum(abs(N1), abs(N2)); EN = E - Nmax
        v = "NOT REPEATED" if hi(E) < .12 else "REPEATED" if min(lo(uk), lo(bg)) > 0 and lo(EN) > 0 else "undetermined"
        print(f"== {stage} {C}: UK {q(uk)} | BG {q(bg)} | E {q(E)} | N UK-1/UK-2 {q(N1)}, BG-1/BG-2 {q(N2)} | E-max|N| {q(EN)} | rule: {v}")
        print("   cross contrasts:", " ".join(f"{u}/{b} {np.mean(pair(X, u, b), 0)[0]:+.3f}" for u in ("UK-1", "UK-2") for b in ("BG-1", "BG-2")))
        print("   surcharge UK, BG:", " ".join(f"{m} {X[m, 'ukr'][0]:+.2f} {X[m, 'bul'][0]:+.2f}" for m in RUNS))
        ka = [pair(K, u, b) for u in ("UK-1", "UK-2") for b in ("BG-1", "BG-2")]; Ea = (np.mean([c[0] for c in ka], 0) + np.mean([c[1] for c in ka], 0)) / 2
        print(f"   without the English anchor (half log2 KL at 16): E {q(Ea)}; clipped cells: {sum(int(np.isnan(X[m, l][0])) for m in RUNS for l in ('ukr', 'bul'))}")
        if C == "wmt24pp" or (wq == 0 and C == "ntrex"):
            nll = lambda m, l: -R[m][C, l, "fp"][:, 2].sum() / R[m][C, l, "fp"][:, 0].sum()
            print("   NLL per token, trained language against base:", " ".join(f"{m} {nll(m, 'ukr' if m[:2] == 'UK' else 'bul') / nll('base', 'ukr' if m[:2] == 'UK' else 'bul') - 1:+.3f}" for m in RUNS[1:]), "| English:", " ".join(f"{m} {nll(m, 'eng') / nll('base', 'eng') - 1:+.3f}" for m in RUNS[1:]))
# who pays (description, after the data): change of half log2 KL per token at 16 levels against the base, no English in it; mean over the two taught languages and the four cross pairs
for stage, wq, corpora in (("cache", 0, ("ntrex", "wmt24pp")), ("weights", 1, ("ntrex",))):
    R = {m: read(m, wq) for m in RUNS}; s = "w" if wq else "u"
    for C in corpora:
        K = {(m, l): np.log(R[m][C, l, f"{s}16"][ix, 1].sum(1) / R[m][C, l, f"{s}16"][ix, 0].sum(1)) / np.log(4) for m in RUNS for l in ("ukr", "bul", "eng")}
        own = -np.mean([K[u, "ukr"] - K["base", "ukr"] for u in ("UK-1", "UK-2")] + [K[b, "bul"] - K["base", "bul"] for b in ("BG-1", "BG-2")], 0)
        oth = np.mean([K[b, "ukr"] - K["base", "ukr"] for b in ("BG-1", "BG-2")] + [K[u, "bul"] - K["base", "bul"] for u in ("UK-1", "UK-2")], 0)
        print(f"== who pays, {stage} {C}: taught language falls {q(own)}, the same language in the sibling rises {q(oth)}, own share {own[0] / (own[0] + oth[0]):.2f}; English changes", {m: round(float((K[m, 'eng'] - K['base', 'eng'])[0]), 2) for m in RUNS[1:]})
