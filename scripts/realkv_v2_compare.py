#!/usr/bin/env python3
"""V2/V4 helper of results/2026-12-19_realkv/PLAN.md: two score files over the same windows, pooled ratio and per-window
differences. Pass rule on the pooled NLL ratio (a/b) per language; the per-window figures are reported as guidelines.

    realkv_v2_compare.py --a dirA/f16_f16 --b dirB/fp --langs en,uk --windows 0-3 --lo 0.99 --hi 1.01 --out x.json
(`--a` and `--b` are path prefixes; `_<lang>.txt` is appended.)
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np


def read(p):
    out, cur = {}, None
    for ln in open(p):
        if ln.startswith("w "):
            cur = int(ln.split()[1])
        elif ln.startswith("lp ") and cur is not None:
            out[cur] = np.array(ln.split()[1:], float)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--langs", default="en,uk")
    ap.add_argument("--windows", default="0-3")
    ap.add_argument("--lo", type=float, required=True)
    ap.add_argument("--hi", type=float, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    w0, w1 = map(int, a.windows.split("-"))
    ws = list(range(w0, w1 + 1))
    res = {"label": a.label, "a": a.a, "b": a.b, "rule": {"pooled_ratio_a_over_b": [a.lo, a.hi]}, "langs": {}}
    ok = True
    for lang in a.langs.split(","):
        A, B = read(f"{a.a}_{lang}.txt"), read(f"{a.b}_{lang}.txt")
        assert all(w in A and w in B for w in ws), (lang, sorted(A)[:5], sorted(B)[:5])
        for w in ws:
            assert len(A[w]) == len(B[w]), (lang, w, len(A[w]), len(B[w]))
        na = np.array([-A[w].sum() for w in ws])
        nb = np.array([-B[w].sum() for w in ws])
        dlp = np.concatenate([np.abs(A[w] - B[w]) for w in ws])
        ratio = float(na.sum() / nb.sum())
        r = dict(windows=ws, pooled_ratio=ratio, passed=bool(a.lo <= ratio <= a.hi),
                 window_dNLL=[round(float(x), 4) for x in na - nb], max_abs_window_dNLL=float(np.max(np.abs(na - nb))),
                 mean_abs_dlp=float(dlp.mean()), max_abs_dlp=float(dlp.max()), scored_tokens=int(sum(len(A[w]) for w in ws)))
        ok &= r["passed"]
        res["langs"][lang] = r
    res["passed"] = bool(ok)
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(a.label, "PASS" if ok else "FAIL", {k: (round(v["pooled_ratio"], 5), v["max_abs_window_dNLL"]) for k, v in res["langs"].items()})
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
