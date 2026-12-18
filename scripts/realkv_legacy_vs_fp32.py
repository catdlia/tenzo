#!/usr/bin/env python3
"""Descriptive side check of T53 (REALKV_REPORT.md, section 10): does the `legacy` regime (bf16 activations, CPU) of the
committed H3 FLORES-32 Qwen2.5-1.5B scores differ from the fp32 regime (T4, kvlib H5, same ids) in the NLL of the base and in the
relative loss of the simulator schemes S3+s4r32 and tenzo_int8? Reads committed score files only (nothing under
results/2026-12-18_kvlib is written). Pooled ratios, paired bootstrap over windows (10 000, seed 0, 95%).

    python3 scripts/realkv_legacy_vs_fp32.py [--out results/2026-12-19_realkv/validation/legacy_vs_fp32_qwen2.5-1.5b.json]
"""
import argparse
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
LEG = ROOT / "results/2026-11-24_agent2/H3/scores/qwen"
F32 = ROOT / "results/2026-12-18_kvlib/h5/scores/qwen2.5-1.5b"
SCHEMES = {"S3+s4r32": "S3_s4r32", "tenzo_int8": "tenzo_int8"}


def nll(p):
    out = {}
    for ln in open(p):
        if ln.startswith("w "):
            t = ln.split()
            out[int(t[1])] = float(t[3])
    return np.array([out[k] for k in sorted(out)])


def ci(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results/2026-12-19_realkv/validation/legacy_vs_fp32_qwen2.5-1.5b.json"))
    a = ap.parse_args()
    d = {rg: {lg: {"fp": nll(base / f"fp_{lg}.txt"), **{k: nll(base / f"{f}_{lg}.txt") for k, f in SCHEMES.items()}}
              for lg in ("en", "uk")} for rg, base in (("legacy", LEG), ("fp32", F32))}
    n = len(d["legacy"]["en"]["fp"])
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, n, n) for _ in range(10000)]
    res = {"windows": n, "bootstrap": "10000, seed 0, 95% percentile, paired over windows", "legacy_over_fp32_base_nll_pct": {}, "rel_loss_pct": {}}
    for lg in ("en", "uk"):
        r = [100 * (d["legacy"][lg]["fp"][i].sum() / d["fp32"][lg]["fp"][i].sum() - 1) for i in idx]
        res["legacy_over_fp32_base_nll_pct"][lg] = dict(point=100 * (d["legacy"][lg]["fp"].sum() / d["fp32"][lg]["fp"].sum() - 1), ci=ci(r))
    for sch in SCHEMES:
        res["rel_loss_pct"][sch] = {}
        for rg in ("legacy", "fp32"):
            rel = {lg: (lambda ix, lg=lg: 100 * (d[rg][lg][sch][ix].sum() / d[rg][lg]["fp"][ix].sum() - 1)) for lg in ("en", "uk")}
            boot = {lg: [rel[lg](i) for i in idx] for lg in rel}
            res["rel_loss_pct"][sch][rg] = {lg: dict(point=rel[lg](slice(None)), ci=ci(boot[lg])) for lg in rel}
            R = [u - e for u, e in zip(boot["uk"], boot["en"])]
            res["rel_loss_pct"][sch][rg]["R_pp"] = dict(point=rel["uk"](slice(None)) - rel["en"](slice(None)), ci=ci(R))
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
