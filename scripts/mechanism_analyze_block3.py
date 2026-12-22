#!/usr/bin/env python3
"""Block 3 analysis: rel of reverse-shift arms vs base; G4 verdict."""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import mechanism_common as C  # noqa: E402

MODELS = ["llama-3.2-3b", "olmo-2-1b", "eurollm-1.7b"]
LANGS = ("en", "uk")


def ci(x):
    x = np.asarray(x)[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (math.nan, math.nan)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/2026-12-22_mechanism")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    idx = np.random.default_rng(0).integers(0, 32, size=(10000, 32))
    rows, stats, meta_all = [], {}, {}
    for m in MODELS:
        d = root / "block3" / m
        if not d.exists():
            continue
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        meta_all[m] = meta
        # identify schemes from meta if present else standard
        schemes = meta.get("schemes", ["ggml:f16:f16", "mech:q4_0:f16:A0:on"] + [f"mech:q4_0:f16:C{al}:on" for al in (0.25, 0.5, 1.0, 2.0)])
        for sch in schemes[1:]:
            arm = sch.split(":")[3]
            for lg in LANGS:
                pb = d / f"ggml_f16_f16_{lg}.txt"
                pa = d / f"{sch.replace(':', '_').replace('+', '_')}_{lg}.txt"
                if not (pb.exists() and pa.exists()):
                    continue
                b, aa = C.read_scores(pb), C.read_scores(pa)
                if sorted(b) != list(range(32)) or sorted(aa) != list(range(32)):
                    continue
                B = np.array([-b[w].sum() for w in range(32)])
                A = np.array([-aa[w].sum() for w in range(32)])
                D = A - B
                rel = 100.0 * D.sum() / B.sum()
                rb = 100.0 * D[idx].sum(1) / B[idx].sum(1)
                lo, hi = ci(rb)
                stats[(m, arm, lg)] = dict(rel=rel, lo=lo, hi=hi, rb=rb)
                rows.append(dict(model=m, arm=arm, lang=lg, rel=rel, rel_lo=lo, rel_hi=hi, nll_base_sum=float(B.sum()), nll_arm_sum=float(A.sum()),
                                 n_tokens=int(sum(len(b[w]) - 1 for w in range(32))), n_windows=32))
    out = root / "block3/block3_scores.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
    cells = {}
    for m in MODELS:
        d = root / "block3" / m
        meta = meta_all.get(m, {})
        gate = meta.get("gate_noquant", {})
        for arm in ("C0.25", "C0.5", "C1.0", "C2.0"):
            for lg in LANGS:
                st = stats.get((m, arm, lg))
                cells.setdefault(m, {}).setdefault(arm, {})[lg] = st
    models_status = {}
    for m in MODELS:
        meta = meta_all.get(m, {})
        gate = meta.get("gate_noquant", {})
        gate_ok = bool(gate) and all(v.get("ok") for v in gate.values())
        st1 = stats.get((m, "C1.0", "en"))
        # also try C1 if script named it so
        if st1 is None:
            st1 = stats.get((m, "C1", "en"))
        if not meta or st1 is None:
            models_status[m] = dict(ok=None, note="not_run/missing", gate_ok=gate_ok)
            continue
        strong = bool(st1["lo"] > 10.0) and gate_ok
        models_status[m] = dict(ok=strong, rel_en_alpha1=st1["rel"], rel_en_lo=st1["lo"], rel_en_hi=st1["hi"], gate_noquant_ok=gate_ok,
                                gate=gate)
    usable = [m for m in MODELS if models_status.get(m, {}).get("ok") is not None]
    if len(usable) < 3:
        verdict = "not_evaluated"
    elif sum(bool(models_status[m]["ok"]) for m in MODELS) >= 2:
        verdict = "confirmed"
    else:
        verdict = "not_confirmed"
    outj = dict(plan="results/2026-12-22_mechanism/PLAN.md", rule="G4: at least 2 of 3 healthy models at alpha=1 have 95% CI lower bound rel_EN > 10 pp and no-quantization gate passes (max|dlp|<=1e-3, |mean dNLL|<=1e-4 on 4 EN + 4 UK windows for every alpha)",
                models=models_status, cells=cells, verdict=verdict)
    (root / "block3/verdict_G4.json").write_text(json.dumps(outj, indent=1, default=lambda o: None) + "\n")
    gates = dict(plan="results/2026-12-22_mechanism/PLAN.md",
                 rule="block 3 no-quantization gate: for every alpha on the first 4 EN + 4 UK windows max|dlp|<=1e-3 and |mean dNLL|<=1e-4",
                 models={m: dict(gate_noquant_ok=models_status.get(m, {}).get("gate_noquant_ok"),
                                 gate=meta_all.get(m, {}).get("gate_noquant")) for m in MODELS})
    (root / "block3/block3_gates.json").write_text(json.dumps(gates, indent=1, default=lambda o: None) + "\n")
    print("G4", verdict, {m: models_status[m] for m in MODELS})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
