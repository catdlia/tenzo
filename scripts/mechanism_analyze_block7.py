#!/usr/bin/env python3
"""Block 7 analysis: prediction table, layerwise L/Q rel+recovery, mean-key M rescue, Greek summary."""
from __future__ import annotations

import csv
import json
import math
import pathlib
import shutil
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import mechanism_common as C  # noqa: E402

B7DIR = ROOT / "results/2026-12-22_mechanism/block7"
MODELS = ["qwen3-1.7b", "apertus-8b"]
LANGS = ["en", "uk", "el"]
N = 16


def ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (math.nan, math.nan)


def load_win(path):
    s = C.read_scores(path)
    assert sorted(s) == list(range(N)), path
    return np.array([-s[w].sum() for w in range(N)])


def boot(B, A, idx):
    D = A - B
    rel = 100.0 * D.sum() / B.sum()
    rb = 100.0 * D[idx].sum(1) / B[idx].sum(1)
    lo, hi = ci(rb)
    return float(rel), lo, hi, rb


def main() -> int:
    idx = np.random.default_rng(0).integers(0, N, size=(10000, N))
    summary = dict(plan="results/2026-12-22_mechanism/PLAN.md", block="7", n_windows=N)

    # ---- prediction
    p = B7DIR / "prediction.json"
    pred_rows = []
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        summary["prediction_regression"] = d.get("regression")
        for name, m in d.get("models", {}).items():
            if m.get("status") == "not_run" or "langs" not in m:
                pred_rows.append(dict(model=name, status=m.get("status", "not_run"), error=m.get("error")))
                continue
            pr = m["prediction"]
            for lg in LANGS:
                x = m["langs"][lg]
                pred_rows.append(dict(model=name, arch=m.get("arch"), status="ok", lang=lg, layers=m.get("layers"),
                                      heads=m.get("heads"), kv_heads=m.get("kv_heads"), head_dim=m.get("head_dim"),
                                      bias_energy_fraction=x.get("bias_energy_fraction"), q4_rel_err_off=x.get("q4_rel_err_off"),
                                      q4_rel_err_on=x.get("q4_rel_err_on"), att_ratio_off=x.get("att_ratio_off"),
                                      att_ratio_on=x.get("att_ratio_on"), pre_rope_mean_energy_fraction=x.get("pre_rope_mean_energy_fraction"),
                                      min_R_att_on=pr["min_R_att_on"], max_R_att_on=pr["max_R_att_on"],
                                      classification=pr["classification"], borderline=pr.get("borderline")))
    if pred_rows:
        keys = []
        for r in pred_rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(B7DIR / "prediction_summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(pred_rows)

    # ---- layerwise (task 2)
    lw_rows, lw_summary = [], {}
    for model in MODELS:
        for lg in LANGS:
            d = B7DIR / "layers" / model / lg
            if not (d / "meta.json").exists():
                continue
            meta = json.loads((d / "meta.json").read_text())
            base_p = d / f"ggml_f16_f16_{lg}.txt"
            a0_p = d / f"mech_q4_0_f16_A0_on_{lg}.txt"
            if not (base_p.exists() and a0_p.exists()):
                continue
            B = load_win(base_p); A0 = load_win(a0_p)
            rel0, lo0, hi0, rb0 = boot(B, A0, idx)
            model_sum = dict(n_layers=meta.get("info", {}).get("layers"), top3_layers=meta.get("selected_layers_top3"),
                             in_sample=meta.get("selection_in_sample", True), single_layer={}, q8={},
                             rel_A0=rel0, rel_A0_lo=lo0, rel_A0_hi=hi0)
            lw_rows.append(dict(model=model, lang=lg, kind="full", arm="A0", layer="", layers="", rel=rel0, rel_lo=lo0, rel_hi=hi0,
                                rel_A0=rel0, recovery=0.0, recovery_lo=0.0, recovery_hi=0.0, recovery_invalid_boot=0,
                                n_windows=N, in_sample=True))
            for l in range(int(meta.get("info", {}).get("layers", 0))):
                pth = d / f"mech_q4_0_f16_L{l}_on_{lg}.txt"
                if not pth.exists():
                    continue
                A = load_win(pth)
                rel, lo, hi, rb = boot(B, A, idx)
                model_sum["single_layer"][str(l)] = dict(rel=rel, lo=lo, hi=hi)
                lw_rows.append(dict(model=model, lang=lg, kind="single_layer", arm=f"L{l}", layer=l, layers=str(l), rel=rel, rel_lo=lo,
                                    rel_hi=hi, rel_A0=rel0, recovery=1.0 - rel / rel0 if rel0 != 0 else None, recovery_lo=None,
                                    recovery_hi=None, recovery_invalid_boot=None, n_windows=N, in_sample=True))
            for sch in meta.get("schemes", []):
                if ":Q" not in sch:
                    continue
                arm = sch.split(":")[3]
                pth = d / (sch.replace(":", "_").replace("+", "_") + f"_{lg}.txt")
                if not pth.exists():
                    continue
                A = load_win(pth)
                rel, lo, hi, rb = boot(B, A, idx)
                with np.errstate(divide="ignore", invalid="ignore"):
                    rcb = 1.0 - rb / rb0
                valid = np.isfinite(rcb) & (rb0 > 0)
                rlo, rhi = ci(rcb[valid])
                rec = 1.0 - rel / rel0 if rel0 != 0 else None
                layers = [int(x) for x in arm[1:].split("-") if x != ""]
                model_sum["q8"][arm] = dict(layers=layers, rel=rel, rel_lo=lo, rel_hi=hi, recovery=rec,
                                            recovery_lo=rlo, recovery_hi=rhi, invalid_boot=int((~valid).sum()))
                lw_rows.append(dict(model=model, lang=lg, kind="q8_worst", arm=arm, layer=",".join(map(str, layers)),
                                    layers=",".join(map(str, layers)), rel=rel, rel_lo=lo, rel_hi=hi, rel_A0=rel0,
                                    recovery=rec, recovery_lo=rlo, recovery_hi=rhi, recovery_invalid_boot=int((~valid).sum()),
                                    n_windows=N, in_sample=True))
            lw_summary.setdefault(model, {})[lg] = model_sum
    if lw_rows:
        keys = ["model", "lang", "kind", "arm", "layer", "layers", "rel", "rel_lo", "rel_hi", "rel_A0", "recovery",
                "recovery_lo", "recovery_hi", "recovery_invalid_boot", "n_windows", "in_sample"]
        with open(B7DIR / "layerwise_scores.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(lw_rows)
    if lw_summary:
        (B7DIR / "layerwise_summary.json").write_text(json.dumps(lw_summary, indent=1) + "\n")

    # ---- mean key (task 3)
    mk_rows, mk_summary = [], {}
    for model in MODELS:
        d = B7DIR / "mean_key" / model
        if not (d / "meta.json").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        gate_ok = bool(meta.get("gate_noquant_M", {}).get("ok"))
        ms = dict(gate_noquant_M=meta.get("gate_noquant_M"), calibration=meta.get("calibration"),
                  mean_key_norms=meta.get("mean_key_norms"), cells={})
        for lg in LANGS:
            bp = d / f"ggml_f16_f16_{lg}.txt"; ap = d / f"mech_q4_0_f16_A0_on_{lg}.txt"; mp = d / f"mech_q4_0_f16_M_on_{lg}.txt"
            if not (bp.exists() and ap.exists() and mp.exists()):
                continue
            B = load_win(bp); A0 = load_win(ap); M = load_win(mp)
            rel0, lo0, hi0, rb0 = boot(B, A0, idx)
            relm, lom, him, rbm = boot(B, M, idx)
            with np.errstate(divide="ignore", invalid="ignore"):
                rcb = 1.0 - rbm / rb0
            valid = np.isfinite(rcb) & (rb0 > 0)
            rlo, rhi = ci(rcb[valid])
            rec = 1.0 - relm / rel0 if rel0 != 0 else None
            guard = rel0 >= 5.0
            if not gate_ok:
                verdict = "not_interpreted"
            elif not guard:
                verdict = "not_interpreted"
            elif him < 5.0:
                verdict = "rescues"
            else:
                verdict = "not_rescues"
            cell = dict(rel_A0=rel0, rel_A0_lo=lo0, rel_A0_hi=hi0, rel_M=relm, rel_M_lo=lom, rel_M_hi=him,
                        recovery=rec, recovery_lo=rlo, recovery_hi=rhi, invalid_boot=int((~valid).sum()),
                        gate_noquant_ok=gate_ok, guard_rel_A0_ge_5=guard, verdict=verdict)
            ms["cells"][lg] = cell
            mk_rows.append(dict(model=model, lang=lg, **cell))
        mk_summary[model] = ms
    if mk_rows:
        keys = ["model", "lang", "rel_A0", "rel_A0_lo", "rel_A0_hi", "rel_M", "rel_M_lo", "rel_M_hi", "recovery",
                "recovery_lo", "recovery_hi", "invalid_boot", "gate_noquant_ok", "guard_rel_A0_ge_5", "verdict"]
        with open(B7DIR / "mean_key_scores.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(mk_rows)
    if mk_summary:
        (B7DIR / "mean_key_summary.json").write_text(json.dumps(mk_summary, indent=1) + "\n")

    # ---- Greek diagnostics (task 4)
    gsrc = B7DIR / "greek" / "greek_diag.json"
    if gsrc.exists():
        shutil.copy2(gsrc, B7DIR / "greek_diag.json")
        gcsv = B7DIR / "greek" / "greek_diag_layers.csv"
        if gcsv.exists():
            shutil.copy2(gcsv, B7DIR / "greek_diag_layers.csv")
        gd = json.loads(gsrc.read_text())
        gsum = {}
        if "en" in gd.get("per_lang", {}) and "el" in gd.get("per_lang", {}):
            en = gd["per_lang"]["en"]; el = gd["per_lang"]["el"]
            layers = []
            for le, ll in zip(en["layers"], el["layers"]):
                re = le["R_att"]; rl = ll["R_att"]
                layers.append(dict(layer=le["layer"], R_en=re, R_el=rl, ratio_el_over_en=(rl / re if re and rl is not None else None)))
            gsum = dict(n_tokens_en=en["n_tokens"], n_tokens_el=el["n_tokens"],
                        windows_en=en["n_windows"], windows_el=el["n_windows"],
                        rel_a0_pp_en=en["rel_a0_pp"], rel_a0_pp_el=el["rel_a0_pp"],
                        layers=layers,
                        note="descriptive; same 16 windows EN/EL; per-token quantiles/correlations in greek_diag.json")
        (B7DIR / "greek_summary.json").write_text(json.dumps(gsum, indent=1) + "\n")
    (B7DIR / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("block7 analysis done", {"pred_rows": len(pred_rows), "lw_rows": len(lw_rows), "mk_rows": len(mk_rows)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
