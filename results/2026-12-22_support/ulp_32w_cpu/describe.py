#!/usr/bin/env python3
"""Description (no verdict) of the 32-window +-1 ULP step perturbation, PLAN §27 31.12 15:38.

delta = 0.5*log2(KL_lang/KL_eng) at u16; change = perturbed variant minus orig.
Usage: describe.py windows_ulp.csv [...]  (raw files: agent2/2026-12-24-agy,
results/2026-12-24_agy/ulp_32w_cpu/<model>/raw/ulp_windows/<model>/ntrex/)
Writes <model>.csv next to this file.
"""
import csv, pathlib, sys
import numpy as np

for path in sys.argv[1:]:
    rows = list(csv.DictReader(open(path)))
    model = rows[0]["model"]
    langs = list(dict.fromkeys(r["lang"] for r in rows))
    var = ["orig"] + [f"step_alt_s{i}" for i in range(5)]
    k = np.full((len(langs), 6, 32), np.nan); n = k.copy()
    for r in rows:
        i = langs.index(r["lang"]), var.index(r["variant"]), int(r["window"])
        assert np.isnan(k[i]); k[i] = float(r["kl_sum"]); n[i] = float(r["n"])
    assert np.isfinite(k).all() and (n == n[:, :1]).all()
    e = langs.index("eng")
    L = [i for i in range(len(langs)) if i != e]
    def change(q):                       # q: lang x variant [x window]
        d = 0.5 * np.log2(q / q[e])      # n cancels in the change
        return (d - d[:, :1])[L, 1:]
    s, w = change(k.sum(2)), change(k)   # sums over 32 windows; single windows
    out = pathlib.Path(__file__).parent / f"{model}.csv"
    with open(out, "w", newline="") as f:
        c = csv.writer(f, lineterminator="\n")
        c.writerow(["model", "lang", "seed", "change_32w_sum", "change_window0", "median_abs_change_window", "max_abs_change_window"])
        for a, i in enumerate(L):
            for b in range(5):
                c.writerow([model, langs[i], b] + [f"{x:.6f}" for x in (s[a, b], w[a, b, 0], np.median(abs(w[a, b])), abs(w[a, b]).max())])
    def top(x):
        a, b = np.unravel_index(abs(x).argmax(), x.shape); return f"{x[a, b]:+.4f} ({langs[L[a]]}, s{b})"
    aw = abs(w)
    print(model, "| 32w max", top(s), "median|.|", f"{np.median(abs(s)):.4f}", "| w0 max", top(w[:, :, 0]),
          "median|.|", f"{np.median(aw[:, :, 0]):.4f}", "| windows: median|.|", f"{np.median(aw):.4f}",
          "p95", f"{np.quantile(aw, .95):.4f}", "max", f"{aw.max():.4f}",
          "| per-window max over 35, median/range", f"{np.median(aw.max((0,1))):.4f} {aw.max((0,1)).min():.4f}..{aw.max((0,1)).max():.4f}")
    print("  32w max by lang", {langs[i]: round(float(abs(s[a]).max()), 4) for a, i in enumerate(L)})
    print("  eng KL change per seed, 0.5*log2:", np.round(0.5*np.log2(k.sum(2)[e, 1:]/k.sum(2)[e, 0]), 4))
