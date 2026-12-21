#!/usr/bin/env python3
"""Block 1 summary and G6 verdict (results/2026-12-22_mechanism/PLAN.md)."""
from __future__ import annotations

import argparse
import csv
import json
import pathlib

import numpy as np

COLLAPSE = ["qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b"]
HEALTHY = ["qwen2.5-14b", "qwen2.5-32b"]
EXTRA = ["qwen2-1.5b", "qwen2.5-72b"]
LANGS = ["en", "uk", "el"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/2026-12-22_mechanism")
    a = ap.parse_args()
    root = pathlib.Path(a.root)
    b = json.loads((root / "block1/block1.json").read_text())
    rows = []
    idx = np.random.default_rng(0).integers(0, 32, size=(10000, 32))
    g6 = {}
    for m, r in b["models"].items():
        if r.get("status") == "not_run":
            rows.append(dict(model=m, status="not_run", error=r.get("error")))
            continue
        for lg in LANGS:
            d = r["langs"][lg]
            e2 = np.array(d["window_att_on_e2"], dtype=np.float64)
            s2 = np.array(d["window_att_on_s2"], dtype=np.float64)
            rb = np.sqrt(e2[idx].sum(1) / s2[idx].sum(1))
            ci = (float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5)))
            rows.append(dict(model=m, status="ok", lang=lg, layers=r["layers"], heads=r["heads"], kv_heads=r["kv_heads"], head_dim=r["head_dim"],
                             bias_energy_fraction=d["bias_energy_fraction"], q4_rel_err_off=d["q4_rel_err_off"], q4_rel_err_on=d["q4_rel_err_on"],
                             att_ratio_off=d["att_ratio_off"], att_ratio_on=d["att_ratio_on"], att_ratio_on_lo=ci[0], att_ratio_on_hi=ci[1],
                             bk_rms=r["bk_rms_global"], bk_max_abs=r["bk_max_abs_global"], n_tokens=d["n_tokens"]))
    with open(root / "block1/summary.csv", "w", newline="", encoding="utf-8") as f:
        keys = ["model", "status", "lang", "layers", "heads", "kv_heads", "head_dim", "bias_energy_fraction", "q4_rel_err_off", "q4_rel_err_on",
                "att_ratio_off", "att_ratio_on", "att_ratio_on_lo", "att_ratio_on_hi", "bk_rms", "bk_max_abs", "n_tokens", "error"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    # G6: collapse vs healthy separation for each language, point estimates (primary per PLAN)
    for lg in LANGS:
        try:
            col = {r["model"]: r["att_ratio_on"] for r in rows if r.get("status") == "ok" and r.get("lang") == lg}
            if not all(m in col for m in COLLAPSE + HEALTHY):
                g6[lg] = dict(ok=None, note="missing model")
                continue
            mn = min(col[m] for m in COLLAPSE)
            mx = max(col[m] for m in HEALTHY)
            g6[lg] = dict(ok=bool(mn > mx), min_collapse=mn, max_healthy=mx, collapse={m: col[m] for m in COLLAPSE}, healthy={m: col[m] for m in HEALTHY},
                          extra={m: col[m] for m in EXTRA if m in col})
        except Exception as e:  # noqa: BLE001
            g6[lg] = dict(ok=None, error=repr(e))
    oks = [g6[lg].get("ok") for lg in LANGS]
    verdict = "confirmed" if all(oks) else ("refuted" if any(x is False for x in oks) else "not_evaluated")
    # PLAN: confirmed if all three languages; if only part -> partially; refuted if no language separates
    if all(x is True for x in oks):
        verdict = "confirmed"
    elif any(x is True for x in oks):
        verdict = "partially"
    else:
        verdict = "refuted"
    out = dict(rule="G6: min_collapse R_att(layer0, rot on) > max_healthy R_att for every language EN/UK/EL; Qwen2-1.5B and Qwen2.5-72B reported separately",
               groups=dict(collapse=COLLAPSE, healthy=HEALTHY, extra=EXTRA), per_lang=g6, verdict=verdict,
               note="R_att = sqrt(sum centered(q.(khat-k)/sqrt(D))^2 / sum centered(q.k/sqrt(D))^2) over queries t>=2, visible keys j<=t, windows, query heads (mapped to kv heads), engine FWHT rot on. Descriptive; no causal claim.")
    (root / "block1/g6.json").write_text(json.dumps(out, indent=1) + "\n")
    print("G6", verdict, {lg: g6[lg].get("ok") for lg in LANGS})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
