#!/usr/bin/env python3
"""Gate G5 and the precision tolerance (PLAN sections 7, 8) from per-token files kept outside git.

    python scripts/bits_g5.py --fp32 RAW/olmo-2-1b.fp32 [--legacy RAW/olmo-2-1b.legacy32] --out results/2026-12-22_bits/gate_g5.json
"""
import argparse
import json
import pathlib

import numpy as np

from bits_analyze import delta
from bits_measure import LEVELS

SIM = pathlib.Path(__file__).resolve().parents[1] / "results/2026-12-19_ggmlbridge/sim/olmo-2-1b.cpu.fp32"


def committed(scheme, lang, nw):
    v = [np.array(x.split()[1:], float) for x in open(SIM / f"{scheme}_{lang}.txt") if x.startswith("lp ")]
    return np.concatenate(v[:nw])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", required=True)
    ap.add_argument("--legacy")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = dict(g5={}, precision={})
    for lang, old in (("eng", "en"), ("ukr", "uk")):
        d = dict(np.load(pathlib.Path(a.fp32) / f"flores_{lang}.npz"))
        s = list(d["schemes"])
        nw = int(d["window"].max()) + 1
        q, f = d["lp"][s.index("ggml:q4_0:q4_0:hada")], d["lp"][s.index("ggml:f16:f16")]
        q0, f0 = committed("ggml_q4_0_q4_0_hada", old, nw), committed("ggml_f16_f16", old, nw)
        assert len(q) == len(q0)
        x, y = q - f, q0 - f0
        e = dict(windows=nw, tokens=len(q), ln_rho=float(np.log(q.sum() / q0.sum())), ln_rho_effect_of_q4_0=float(np.log(q0.sum() / f0.sum())), median_abs_dlp=float(np.median(abs(q - q0))), max_abs_dlp=float(abs(q - q0).max()),
                 f16_max_abs_dlp=float(abs(f - f0).max()), corr=float(np.corrcoef(x, y)[0, 1]), sumsq_ratio=float((x ** 2).sum() / (y ** 2).sum()), fp_vs_f16_max=float(abs(d["lp_fp"] - f0).max()))
        e["pass"] = bool(abs(e["ln_rho"]) <= 0.005 and e["median_abs_dlp"] <= 0.01 and e["corr"] >= 0.99 and 0.95 <= e["sumsq_ratio"] <= 1.05)
        R["g5"][lang] = e
    if a.legacy:
        c = {}
        for tag, p in (("fp32", a.fp32), ("legacy32", a.legacy)):
            for lang in ("eng", "ukr"):
                d = dict(np.load(pathlib.Path(p) / f"flores_{lang}.npz"))
                m = (d["pos"] >= 0) & (d["window"] < 4)
                s = list(d["schemes"])
                c[tag, lang] = np.array([d["kl"][s.index(f"u{x}"), m].mean() for x in LEVELS])
        P = R["precision"]
        P["ln_kl_ratio"] = {g: {f"L{x}": float(v) for x, v in zip(LEVELS, np.log(c["legacy32", g] / c["fp32", g]))} for g in ("eng", "ukr")}
        P["delta_difference"] = {f"L{t}": float(delta(list(LEVELS), c["legacy32", "eng"], c["legacy32", "ukr"], t)[0] - delta(list(LEVELS), c["fp32", "eng"], c["fp32", "ukr"], t)[0]) for t in (16, 8, 4)}
        P["pass_kl"] = all(abs(v) <= 0.05 for g in P["ln_kl_ratio"].values() for k, v in g.items() if 4 <= int(k[1:]) <= 64)
        P["pass_delta"] = all(abs(v) <= 0.03 for v in P["delta_difference"].values())
    pathlib.Path(a.out).write_text(json.dumps(R, indent=1) + "\n")
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
