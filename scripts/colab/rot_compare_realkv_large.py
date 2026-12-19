#!/usr/bin/env python3
"""Amendment C5-A1 of results/2026-12-19_realkv_large/PLAN.md: DESCRIPTIVE comparison "attention rotation off" against "on" (no verdict).

For every model and corpus present in both trees

    results/2026-12-19_realkv_large/scores/<corpus>/<model>.cuda-a100.q8_0            (rot on, the llama.cpp default at the pin; C5)
    results/2026-12-19_realkv_large/rotoff/scores/<corpus>/<model>.cuda-a100-rotoff.q8_0   (LLAMA_ATTN_ROT_DISABLE=1; C5-B)

and every K/V pair of the grid, it takes the three quantities of the analysis script -- relative NLL loss in English (`rel_en_pp`), in the second language
(`rel_l_pp`) and R = rel_l - rel_en (`R_pp`), all in percentage points of the model's own f16/f16 NLL -- for both states, and the difference
**rot off minus rot on** with a paired bootstrap interval (the same 10 000 resamples of window indices, seed 0, for both states; the windows are the same
committed windows). Nothing is computed that is not in `scripts/analyze_realkv_large.py` (its `Run`, `ci` and `diff` are imported, not copied); the output is
`rotoff/rot_compare.csv`. It also reports, per model and corpus, whether the f16/f16 scores of the two states are equal (the identity check of the amendment).

    scripts/colab/rot_compare_realkv_large.py [--run results/2026-12-19_realkv_large]
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_realkv_large as A  # noqa: E402

KEYS = ("rel_en_pp", "rel_l_pp", "R_pp")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "results/2026-12-19_realkv_large"))
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    rows, ident = [], []
    for corpus, cc in A.CORPORA.items():
        offbase = run / "rotoff" / "scores" / corpus
        if not offbase.exists():
            continue
        idx = np.random.default_rng(0).integers(0, cc["n"], size=(A.BOOT, cc["n"]))
        for doff in sorted(p for p in offbase.iterdir() if p.is_dir()):
            model = doff.name.rsplit(".", 2)[0]
            don = run / "scores" / corpus / f"{model}.cuda-a100.q8_0"
            if not don.is_dir():
                continue
            roff, ron = A.Run(corpus, doff), A.Run(corpus, don)
            if not (roff.has(A.BASE) and ron.has(A.BASE)):
                continue
            # identity of the f16/f16 scores of the two states (the rotation touches a quantized cache only)
            for lg in roff.langs:
                x, y = A.M.read_scores(doff / f"f16_f16_{lg}.txt"), A.M.read_scores(don / f"f16_f16_{lg}.txt")
                same = sorted(x) == sorted(y)
                mx = max((float(np.max(np.abs(np.asarray(x[w]) - np.asarray(y[w])))) for w in x if w in y), default=None) if same else None
                ident.append(dict(corpus=corpus, model=model, language=lg, windows=len(x), same_windows=same, max_abs_dlp=mx))
            cfgs = [c for c in roff.configs() if c != A.BASE and ron.has(c)]
            soff = {c: roff.stats(c, idx) for c in cfgs}
            son = {c: ron.stats(c, idx) for c in cfgs}
            for c in cfgs:
                row = dict(corpus=corpus, language=roff.lang, model=model, type_k=c[0], type_v=c[1], windows=cc["n"])
                for k in KEYS:
                    d = A.diff(soff[c], son[c], k)
                    lo_off, hi_off = A.ci(soff[c]["boot"][k])
                    lo_on, hi_on = A.ci(son[c]["boot"][k])
                    row.update({f"{k}_on": A.point(son[c], k), f"{k}_on_lo": lo_on, f"{k}_on_hi": hi_on,
                                f"{k}_off": A.point(soff[c], k), f"{k}_off_lo": lo_off, f"{k}_off_hi": hi_off,
                                f"{k}_off_minus_on": d["diff"], f"{k}_off_minus_on_lo": d["ci"][0], f"{k}_off_minus_on_hi": d["ci"][1]})
                rows.append(row)
    out = run / "rotoff"
    if rows:
        with open(out / "rot_compare.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if ident:
        with open(out / "f16_identity.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(ident[0]))
            w.writeheader()
            w.writerows(ident)
    print(len(rows), "rows;", "f16 identity:", [(i["model"], i["language"], i["max_abs_dlp"]) for i in ident])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
