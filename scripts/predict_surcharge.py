#!/usr/bin/env python3
"""Can the surcharge delta (bits, L=16, NTREX) of an unseen model be guessed from base NLL alone, without quantization?
x = ln(NLL per character of the language / the same for English), on parallel text. Equal weight per family.
Primary rule: delta = b * x (through the origin: English is 0 by definition). Baselines: always 0; always the median delta of the fit set.
Fit set: healthy, not adapted models of commit 6229881. Usage: predict_surcharge.py [fit]  (test on new models: test_surcharge.py, later)"""
import csv, json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import recount_support as S, recount_d6 as R
from recount_bits import git, ROOT
FIT_REF = "6229881"


def cells(ref):
    M, B = S.load(ref), R.nll(ref); C = {l: float(np.sum(v)) for l, v in json.loads(git("show", f"{ref}:results/2026-12-22_support/ids_meta.json"))["chars"]["ntrex"].items()}
    ad = {S.norm(r["adapted_repo"]) for r in csv.DictReader(open(ROOT / "results/paper/ADAPT_PAIRS.csv"))}; out = []
    for m in M:
        if m in ad or M[m]["family"] == "Qwen2.5": continue
        for l, g in S.LANGS.items():
            d = S.bits(M[m], "ntrex", g, np.ones((1, 32)))
            if d is not None: out.append((M[m]["family"], m, l, float(d[0]), float(np.log(B[m, "ntrex", g][0] / C[g] / (B[m, "ntrex", "eng"][0] / C["eng"])))))
    return out


def weights(c):  # equal weight per family, then per model, then per cell
    fam = {}; [fam.setdefault(r[0], {}).setdefault(r[1], []).append(r) for r in c]
    return np.array([1 / len(fam) / len(fam[r[0]]) / len(fam[r[0]][r[1]]) for r in c])


def fit(c):
    w = weights(c); y, x = np.array([r[3] for r in c]), np.array([r[4] for r in c]); A = np.stack([np.ones_like(x), x], 1); i = np.argsort(y); cw = np.cumsum(w[i])
    return dict(origin=[0., float((w * x * y).sum() / (w * x * x).sum())], intercept=[float(v) for v in np.linalg.solve(A.T @ (A * w[:, None]), A.T @ (w * y))], median=[float(y[i][np.searchsorted(cw, .5)]), 0.], zero=[0., 0.])


def errors(c, F):
    y, x = np.array([r[3] for r in c]), np.array([r[4] for r in c]); return {k: np.abs(y - a - b * x) for k, (a, b) in F.items()}


def main():
    c = cells(FIT_REF); F = fit(c); fams = sorted({r[0] for r in c}); print(f"{len(c)} cells, {len({r[1] for r in c})} models, families {fams}"); print("fit on all:", {k: [round(z, 3) for z in v] for k, v in F.items()})
    rows = {}
    for f in fams:
        te = [r for r in c if r[0] == f]; e = errors(te, fit([r for r in c if r[0] != f])); rows[f] = {k: (float(np.median(v)), float(v.mean()), float((v < .1).mean())) for k, v in e.items()}
        print(f"  left out {f:11s}", " | ".join(f"{k} MAE {v[1]:.3f}, within 0.1: {v[2]:.0%}" for k, v in rows[f].items()))
    print("mean over families:", {k: dict(MAE=round(float(np.mean([rows[f][k][1] for f in fams])), 3), within_01=round(float(np.mean([rows[f][k][2] for f in fams])), 2), beats_median_in=sum(rows[f][k][1] < rows[f]["median"][1] for f in fams)) for k in F})
    json.dump(dict(ref=FIT_REF, coef=F, cells=c), open(ROOT / "results/paper/predict_surcharge_fit.json", "w"), indent=1)


if __name__ == "__main__":
    main()
