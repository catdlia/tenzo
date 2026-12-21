#!/usr/bin/env python3
"""E13 verdicts S1-S4 (PLAN section 8) and descriptive S4 tables from section-6 CSV rows (+ n_ctx).

The input is the CSV format of section 6 of PLAN.md (results/2026-12-20_e13/PLAN.md, amendment A1 adds `n_ctx` after the
section-6 columns), e.g. rows produced from the survey, T54 (ggmlbridge / B-A6) or Colab / E13-L branches. No model is run.

Conventions:
  * Rows are gated: only v1 and v2lite equal pass/passed/true/1/yes/ok or pass_inherited enter a verdict (PLAN section 11
    and amendment A3 item 2; pass_inherited is equivalent to pass and is marked in the tables).
  * A3 item 1 n_ctx rule: a row is accepted if n_ctx >= the A1 value for (model, language); if f16/f16 EN rows on the
    same model/device at two different n_ctx give a pooled-NLL ratio outside [0.9999, 1.0001], rows of that
    model/device with an n_ctx other than A1 are rejected until recomputed per A1.
  * One (model, weights, device) is the unit of a table; the default weights filter is Q8_0 (`--weights`). Rows of another
    device are never mixed in S1/S2/S4 cells; S3 reports the device of every model and never claims causality.
  * rel in percent, R in percentage points; S1 uses the 95% upper/lower bounds already stored in the CSV.
  * S3 Spearman uses log(pretrain_tokens / params) from covariates.csv (unknown tokens excluded) and 10 000 bootstrap
    resamples over models, seed 0. One Q8_0 row per (model, rot) is selected by the approved A2 source priority
    (own E13 including T54 B-A6 > T53 > survey > C5, then deterministic device/source tie break); the reported
    source/device is printed.
  * S1-V (amendment A4) checks S1 on held-out NTREX-128 windows for cells where FLORES S1 had a violation.
  * S4 computes kappa_L = base NLL per Unicode character at f16/f16 and fertility from the base row. nll_base/nll units
    are declared per input file (`--nll-units`, default pooled sums per T54 B-A6 item 5; the Colab E13-L table script
    writes per-token means). The convention is detected from nll_base/n_tokens and a mismatch raises loudly; never
    silently corrected.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "kvselect"))
sys.path.insert(0, str(ROOT / "scripts"))
from kvselect import core  # noqa: E402
from kvselect.core import Config  # noqa: E402

try:
    import e13_registry as REG  # noqa: E402
except Exception:  # pragma: no cover - registry is optional for unit tests
    REG = None

ENTENCE = 209  # FLORES-200 devtest sentences used by the 32 T53 windows (PLAN A1)
BASE = ("f16", "f16")
S4_CONFIGS = [("on", "q8_0", "q4_0"), ("off", "q8_0", "q4_0"), ("on", "q4_0", "q4_0"), ("off", "q4_0", "q4_0")]
# S3 source priority (own E13 rows first, then T53, survey, C5); fixed in code before any real S3 computation.
S3_SOURCE_PRIORITY = ("ggmlbridge", "e13", "kvselect", "t53", "survey", "c5")

# Short language metadata for S4 (descriptive features: alphabet, family/branch, Japanese is the one-off row).
LANG_META = {
    "eng": dict(code="eng_Latn", alphabet="Latin", family="Germanic (Indo-European)", one_off=False),
    "deu": dict(code="deu_Latn", alphabet="Latin", family="Germanic (Indo-European)", one_off=False),
    "ukr": dict(code="ukr_Cyrl", alphabet="Cyrillic", family="Slavic (Indo-European)", one_off=False),
    "bul": dict(code="bul_Cyrl", alphabet="Cyrillic", family="Slavic (Indo-European)", one_off=False),
    "pol": dict(code="pol_Latn", alphabet="Latin", family="Slavic (Indo-European)", one_off=False),
    "ces": dict(code="ces_Latn", alphabet="Latin", family="Slavic (Indo-European)", one_off=False),
    "tur": dict(code="tur_Latn", alphabet="Latin", family="Turkic", one_off=False),
    "ell": dict(code="ell_Grek", alphabet="Greek", family="Hellenic (Indo-European)", one_off=False),
    "fra": dict(code="fra_Latn", alphabet="Latin", family="Romance (Indo-European)", one_off=False),
    "kaz": dict(code="kaz_Cyrl", alphabet="Cyrillic", family="Turkic", one_off=False),
    "fin": dict(code="fin_Latn", alphabet="Latin", family="Finnic (Uralic)", one_off=False),
    "kat": dict(code="kat_Geor", alphabet="Georgian", family="Kartvelian", one_off=False),
    "arb": dict(code="arb_Arab", alphabet="Arabic", family="Semitic (Afro-Asiatic)", one_off=False),
    "hin": dict(code="hin_Deva", alphabet="Devanagari", family="Indo-Aryan (Indo-European)", one_off=False),
    "zho": dict(code="zho_Hans", alphabet="Han (Simplified)", family="Sinitic (Sino-Tibetan)", one_off=False),
    "jpn": dict(code="jpn_Jpan", alphabet="Japanese (Kanji/Kana)", family="Japonic", one_off=True),
}
SET_G = ["qwen2.5-1.5b", "qwen3-1.7b-base", "llama-3.2-3b", "gemma-3-4b-pt", "eurollm-1.7b", "llama-3.1-8b"]
SET_L = ["qwen2.5-14b", "qwen2.5-32b", "gemma-2-27b-it"]
SET_S_EXTRA = ["qwen2.5-0.5b", "qwen2.5-3b", "qwen3-0.6b-base", "qwen3-4b-base", "llama-3.2-1b", "gemma-3-1b-pt",
               "olmo-2-0425-1b", "smollm2-1.7b"]


def norm_lang(x: str) -> str:
    return core.norm_lang(x)


def family_of(model: str) -> str:
    m = model.lower()
    if m.startswith("qwen"):
        return "qwen"
    if m.startswith("llama"):
        return "llama"
    if m.startswith("gemma") or m.startswith("mamaylm") or m.startswith("bggpt") or m.startswith("lapa"):
        return "gemma"
    if m.startswith("eurollm"):
        return "eurollm"
    for p in ("olmo", "smollm", "mistral", "spectra", "bitnet"):
        if m.startswith(p):
            return p
    return m.split("-")[0]


def sets_of(model: str) -> set[str]:
    if REG is not None:
        if model in REG.MODELS:
            return set(REG.MODELS[model][1])
        if model in REG.MEASURED_EXTRA:
            return {"S"}
    if model in SET_G:
        return {"G", "S"}
    if model in SET_L:
        return {"L", "S"}
    if model in SET_S_EXTRA:
        return {"S"}
    return set()


def _finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _rank(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=float)
    i = 0
    while i < len(a):
        j = i + 1
        while j < len(a) and a[order[j]] == a[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return ranks


def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 2:
        return float("nan")
    rx, ry = _rank(x), _rank(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def bootstrap_spearman(x, y, idx=None, boot: int = 10000, seed: int = 0):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    point = spearman(x, y)
    if n < 3 or not math.isfinite(point):
        return point, float("nan"), float("nan")
    if idx is None or np.asarray(idx).shape[1] != n:
        idx = np.random.default_rng(seed).integers(0, n, size=(boot, n))
    vals = np.array([spearman(x[i], y[i]) for i in idx])
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return point, float("nan"), float("nan")
    return point, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def load_rows(paths) -> list[dict]:
    return core.load_rows(paths)


def build_groups(rows: list[dict], weights: str | None = "Q8_0", allow_na_v2lite: bool = False, a1_meta=None):
    """Build one gated table per (model, weights, device) from section-6 rows.

    Returns (groups, info): groups is a list of dicts {model, weights, device, tab, n_rows}; rows failing V1/V2-lite or
    the A3 n_ctx rule are excluded by core.gated (reported in info). Malformed duplicates raise."""
    rows_all = list(rows)
    wfilter = [r for r in rows_all if weights is None or str(r.get("weights", "")).lower() == str(weights).lower()]
    a1 = a1_meta if isinstance(a1_meta, dict) else core.load_a1_n_ctx(a1_meta)
    n_ctx_report = {}
    passed = core.gated(wfilter, allow_na_v2lite=allow_na_v2lite, a1=a1 or None, n_ctx_report=n_ctx_report)
    info = {
        "n_rows_input": len(rows_all),
        "n_rows_weights_match": len(wfilter),
        "n_rows_pass_gates": len(passed),
        "weights_filter": weights,
        "failed_v1": sum(1 for r in wfilter if not core.is_pass(r.get("v1"))),
        "failed_v2lite": sum(1 for r in wfilter if core.is_pass(r.get("v1")) and not core.is_pass(r.get("v2lite"))
                             and not (allow_na_v2lite and str(r.get("v2lite", "")).strip().lower() == "na")),
        "n_v2lite_inherited": sum(1 for r in passed if core.is_inherited_v2lite(r.get("v2lite"))),
        "n_ctx_rule": n_ctx_report,
        "models_input": sorted({r["model"] for r in rows_all}),
    }
    keys = sorted({(r["model"], str(r.get("weights", "")).lower(), str(r.get("device", "")).lower()) for r in passed})
    groups = []
    for model, w, dev in keys:
        sub = [r for r in passed if r["model"] == model and str(r.get("weights", "")).lower() == w
               and str(r.get("device", "")).lower() == dev]
        tab = core.table_for(sub, model, weights=None, device=None, allow_na_v2lite=allow_na_v2lite)
        if not tab:
            continue
        # keep the original casing of weights/device for the output
        r0 = next(iter(tab.values()))
        r0 = next(iter(r0.values()))
        groups.append({"model": model, "weights": r0.get("weights", w).lower(), "device": r0.get("device", dev).lower(),
                       "tab": tab, "n_rows": len(sub)})
    return groups, info


def primary_groups(groups):
    """One primary group per model (most table cells); other device/weight groups are reported as a warning."""
    by = {}
    for g in groups:
        by.setdefault(g["model"], []).append(g)
    out, warnings = {}, []
    for m, gs in by.items():
        gs = sorted(gs, key=lambda g: (-sum(len(v) for v in g["tab"].values()), g["device"], g["weights"]))
        out[m] = gs[0]
        if len(gs) > 1:
            warnings.append({"model": m, "chosen": (gs[0]["weights"], gs[0]["device"]),
                             "other": [(g["weights"], g["device"]) for g in gs[1:]]})
    return out, warnings


def _safe_choose(tab, langs, x, gap_y=None):
    try:
        return core.choose_quality(tab, langs, x, gap_y)
    except ValueError:  # e.g. no base row for a model/language pair that failed V1 (has no rows)
        return None


def _has_quantized(tab) -> bool:
    return any(not (c.rot == "na" and c.K == BASE[0] and c.V == BASE[1]) for c in tab)


def _cell_eval(tab, model, weights, device, langs, xs):
    cells = []
    for L in langs:
        for x in xs:
            c_en = _safe_choose(tab, ["eng"], x)
            c_l = _safe_choose(tab, [L], x)
            if c_en is None or c_l is None:
                cells.append({"model": model, "weights": weights, "device": device, "lang": L, "X": x,
                              "c_en": None, "c_en_K": None, "c_en_V": None, "c_en_rot": None, "c_en_bytes": None,
                              "c_en_fallback": None, "c_l": None, "c_l_K": None, "c_l_V": None, "c_l_rot": None,
                              "c_l_bytes": None, "c_l_fallback": None, "rel_L_at_c_en_lo": None, "violation": False,
                              "evaluated": False, "bytes_ratio_cL_over_cEN": None, "rot_differs": None})
                continue
            row = tab.get(c_en.config, {}).get(L)
            rel_lo = _num(row.get("rel_lo")) if row is not None else float("nan")
            evaluated = row is not None and _finite(rel_lo)
            violation = bool(evaluated and rel_lo > x)
            bytes_ratio = (c_l.bytes_per_token / c_en.bytes_per_token) if c_en.bytes_per_token else float("nan")
            cells.append({
                "model": model, "weights": weights, "device": device, "lang": L, "X": x,
                "c_en": c_en.config.name, "c_en_K": c_en.config.K, "c_en_V": c_en.config.V, "c_en_rot": c_en.config.rot,
                "c_en_bytes": c_en.bytes_per_token, "c_en_fallback": c_en.fallback,
                "c_l": c_l.config.name, "c_l_K": c_l.config.K, "c_l_V": c_l.config.V, "c_l_rot": c_l.config.rot,
                "c_l_bytes": c_l.bytes_per_token, "c_l_fallback": c_l.fallback,
                "rel_L_at_c_en_lo": rel_lo, "violation": violation, "evaluated": bool(evaluated),
                "bytes_ratio_cL_over_cEN": bytes_ratio,
                "rot_differs": c_en.config.rot != c_l.config.rot,
            })
    return cells


def evaluate_s1(groups, models, langs, xs=(0.5, 1.0, 2.0)):
    """S1 (PLAN section 8) on one table per model; returns summary + cell table."""
    models = list(models)
    langs = [norm_lang(l) for l in langs if norm_lang(l) != "eng"]
    by_model, warnings = primary_groups(groups)
    cells, missing_models, missing_langs = [], [], {}
    for m in models:
        g = by_model.get(m)
        if g is None:
            missing_models.append(m)
            continue
        tab = g["tab"]
        if not _has_quantized(tab):
            missing_models.append(m)
            continue
        have = {l for c in tab for l in tab[c]}
        miss = [l for l in langs if l not in have]
        if miss:
            missing_langs[m] = miss
        cells.extend(_cell_eval(tab, m, g["weights"], g["device"], langs, list(xs)))
    evaluated = [c for c in cells if c["evaluated"]]
    expected = len(models) * len(langs) * len(xs)
    violations = [c for c in evaluated if c["violation"]]
    # families with a violating model at each X
    by_x = {}
    for x in xs:
        vx = [c for c in violations if c["X"] == x]
        fams = sorted({family_of(c["model"]) for c in vx})
        by_x[str(x)] = {"n_violating_cells": len(vx),
                        "models_with_violation": sorted({c["model"] for c in vx}),
                        "families_with_violation": fams,
                        "enough_for_confirmed": len(fams) >= 2 and len({c["model"] for c in vx}) >= 2}
    confirmed = any(v["enough_for_confirmed"] for v in by_x.values())
    complete = (len(evaluated) == expected and not missing_models and not missing_langs)
    # if the cells list is shorter than expected because a model was skipped, complete is already false
    if confirmed:
        verdict = "підтверджено"
    elif not violations and complete and len(cells) == expected:
        verdict = "спростовано"
    else:
        verdict = "невизначено"
    ev_x = [c for c in evaluated if c.get("bytes_ratio_cL_over_cEN") is not None]
    ratios = [c["bytes_ratio_cL_over_cEN"] for c in ev_x if _finite(c.get("bytes_ratio_cL_over_cEN"))]
    summary = {
        "verdict": verdict,
        "confirmed": bool(confirmed),
        "complete": bool(complete),
        "expected_cells": expected, "evaluated_cells": len(evaluated),
        "violating_cells": len(violations),
        "violation_share": (len(violations) / len(evaluated)) if evaluated else None,
        "by_X": by_x,
        "missing_models": missing_models, "missing_langs": missing_langs,
        "descriptive": {
            "bytes_ratio_median": float(np.median(ratios)) if ratios else None,
            "bytes_ratio_min": float(min(ratios)) if ratios else None,
            "bytes_ratio_max": float(max(ratios)) if ratios else None,
            "n_rot_differs": sum(1 for c in ev_x if c.get("rot_differs")),
            "rot_differs_share": (sum(1 for c in ev_x if c.get("rot_differs")) / len(ev_x)) if ev_x else None,
            "n_fallback_cells": sum(1 for c in ev_x if c.get("c_en_fallback") or c.get("c_l_fallback")),
        },
        "warnings": warnings,
    }
    return summary, cells


def _config_label(rot, K, V, bytes_per_token=None) -> dict:
    c = Config(rot, K, V)
    d = {"config": c.name, "K": c.K, "V": c.V, "rot": c.rot}
    if bytes_per_token is not None and _finite(bytes_per_token):
        d["bytes_per_token"] = float(bytes_per_token)
    d.update(c.flags())
    return d


def s1v_configurations(flores_groups, models=None, langs=None, xs=(0.5, 1.0, 2.0)):
    """A4: configurations for NTREX S1-V from FLORES grid G: f16/f16 plus every distinct c_EN and c_L."""
    models = list(models or SET_G)
    langs = [norm_lang(x) for x in (langs or ["eng", "deu", "ukr", "bul", "pol", "ces", "tur", "ell"])]
    s1, cells = evaluate_s1(flores_groups, models, langs, xs)
    by_model = {m: {"model": m, "configs": {}, "cells": []} for m in models}
    by_model_group = {g["model"]: g for g in primary_groups(flores_groups)[0].values()}
    for m in models:
        tab = by_model_group.get(m, {}).get("tab", {})
        base_cfg = Config("na", *BASE)
        b = None
        if base_cfg in tab:
            first = next(iter(tab[base_cfg].values()))
            b = _num(first.get("bytes_per_token"))
        by_model[m]["configs"][(base_cfg.rot, base_cfg.K, base_cfg.V)] = _config_label(base_cfg.rot, base_cfg.K, base_cfg.V, b)
    for c in cells:
        m = c["model"]
        if m not in by_model:
            continue
        rec = {k: c.get(k) for k in ("model", "weights", "device", "lang", "X", "c_en", "c_en_K", "c_en_V", "c_en_rot",
                                     "c_en_bytes", "c_en_fallback", "c_l", "c_l_K", "c_l_V", "c_l_rot", "c_l_bytes",
                                     "c_l_fallback", "rel_L_at_c_en_lo", "violation", "evaluated")}
        by_model[m]["cells"].append(rec)
        for suffix in ("en", "l"):
            K, V, rot, b = c.get(f"c_{suffix}_K"), c.get(f"c_{suffix}_V"), c.get(f"c_{suffix}_rot"), c.get(f"c_{suffix}_bytes")
            if K is not None and V is not None and rot is not None:
                by_model[m]["configs"][(rot, K, V)] = _config_label(rot, K, V, b)
    out_models = {}
    for m in models:
        cfg_list = sorted(by_model[m]["configs"].values(), key=lambda d: (d.get("bytes_per_token", float("inf")),
                                                                           d["rot"], d["K"], d["V"]))
        out_models[m] = {"model": m, "configs": cfg_list, "config_names": [d["config"] for d in cfg_list],
                         "cells": by_model[m]["cells"],
                         "violation_cells": [c for c in by_model[m]["cells"] if c["violation"]]}
    return {
        "amendment": "A4",
        "description": "NTREX S1-V configurations per set-G model: f16/f16 and all distinct c_EN, c_L from FLORES grid G X=0.5,1,2 %",
        "models": out_models,
        "matrix_languages": langs,
        "matrix_rule": "each configuration of the model list is run on all main languages of the matrix (superset of verdict and descriptive needs); device/weights must match the FLORES rows",
        "verdict_rule_notes": [
            "at least half of the FLORES violation cells: 2*n_reproduced >= n_cells (A4 does not spell out the odd-n case)",
            "missing NTREX cells count in the denominator for 'reproduced' and block 'not reproduced' (requires all cells evaluated); otherwise indeterminate",
            "if FLORES violations lie in only one family, 'reproduced' needs two families and is therefore unreachable by the letter of A4",
            "V2-lite of NTREX rows is the model-level status from the FLORES phase (pass or pass_inherited per A3.2); the A3.2 f16/f16 EN/UK byte/ratio evidence belongs to the FLORES corpus, not to NTREX",
        ],
        "n_violation_cells": sum(len(v["violation_cells"]) for v in out_models.values()),
        "flores_s1_verdict": s1.get("verdict"),
        "flores_s1_complete": s1.get("complete"),
        "flores_s1_missing_models": s1.get("missing_models"),
        "flores_s1_missing_langs": s1.get("missing_langs"),
    }


def evaluate_s1v(flores_groups, ntrex_groups, models=None, langs=None, xs=(0.5, 1.0, 2.0)):
    """S1-V (amendment A4): S1 held-out check on NTREX-128.

    Cells are (model, L, X) where S1 on FLORES had a violation. Reproduced if on NTREX lower 95% CI
    rel_L(c_EN) > X; reproduced verdict needs at least half of these cells and at least two model families;
    not reproduced if none reproduced in any cell (all cells evaluated); otherwise indeterminate.
    No FLORES violations -> no S1-V verdict. Descriptive: share of cells where on NTREX upper 95% CI
    rel_L(c_L) <= X.
    """
    models = list(models or SET_G)
    langs = [norm_lang(x) for x in (langs or ["eng", "deu", "ukr", "bul", "pol", "ces", "tur", "ell"])]
    flores_s1, flores_cells = evaluate_s1(flores_groups, models, langs, xs)
    vcells = [c for c in flores_cells if c.get("violation")]
    ntrex_by_key = {(g["model"], str(g["weights"]).lower(), str(g["device"]).lower()): g for g in ntrex_groups}
    cells = []
    for fc in vcells:
        key = (fc["model"], str(fc["weights"]).lower(), str(fc["device"]).lower())
        g = ntrex_by_key.get(key)
        tab = g["tab"] if g is not None else {}
        cfg_en = Config(fc["c_en_rot"], fc["c_en_K"], fc["c_en_V"])
        cfg_l = Config(fc["c_l_rot"], fc["c_l_K"], fc["c_l_V"])
        L, x = fc["lang"], fc["X"]
        row_en = tab.get(cfg_en, {}).get(L) if tab else None
        row_l = tab.get(cfg_l, {}).get(L) if tab else None
        en_lo = _num(row_en.get("rel_lo")) if row_en is not None else float("nan")
        en_eval = row_en is not None and _finite(en_lo)
        reproduced = bool(en_eval and en_lo > x)
        cl_hi = _num(row_l.get("rel_hi")) if row_l is not None else float("nan")
        cl_eval = row_l is not None and _finite(cl_hi)
        cl_le = bool(cl_eval and cl_hi <= x)
        cells.append({
            "model": fc["model"], "weights": fc["weights"], "device": fc["device"], "lang": L, "X": x,
            "c_en": cfg_en.name, "c_en_K": cfg_en.K, "c_en_V": cfg_en.V, "c_en_rot": cfg_en.rot,
            "c_l": cfg_l.name, "c_l_K": cfg_l.K, "c_l_V": cfg_l.V, "c_l_rot": cfg_l.rot,
            "flores_rel_L_at_c_en_lo": fc["rel_L_at_c_en_lo"],
            "ntrex_group_missing": g is None,
            "ntrex_en_evaluated": bool(en_eval),
            "ntrex_rel_L_at_c_en_lo": en_lo if _finite(en_lo) else None,
            "ntrex_reproduced": reproduced,
            "ntrex_c_l_evaluated": bool(cl_eval),
            "ntrex_rel_L_at_c_l_hi": cl_hi if _finite(cl_hi) else None,
            "ntrex_c_l_upper_le_X": cl_le if cl_eval else None,
        })
    n = len(cells)
    n_rep = sum(1 for c in cells if c["ntrex_reproduced"])
    families_rep = sorted({family_of(c["model"]) for c in cells if c["ntrex_reproduced"]})
    en_complete = all(c["ntrex_en_evaluated"] for c in cells) if n else False
    if n == 0:
        verdict = "немає порушень"
        has_verdict = False
    else:
        has_verdict = True
        if (2 * n_rep >= n) and len(families_rep) >= 2:
            verdict = "відтворено"
        elif en_complete and n_rep == 0:
            verdict = "не відтворено"
        else:
            verdict = "невизначено"
    cl_eval_cells = [c for c in cells if c["ntrex_c_l_evaluated"]]
    cl_le_count = sum(1 for c in cl_eval_cells if c["ntrex_c_l_upper_le_X"])
    summary = {
        "verdict": verdict,
        "has_verdict": has_verdict,
        "n_flores_violation_cells": n,
        "n_reproduced": n_rep,
        "reproduced_share": (n_rep / n) if n else None,
        "families_with_reproduction": families_rep,
        "enough_for_reproduced": bool(n > 0 and 2 * n_rep >= n and len(families_rep) >= 2),
        "ntrex_en_complete": bool(en_complete),
        "n_ntrex_en_evaluated": sum(1 for c in cells if c["ntrex_en_evaluated"]),
        "n_ntrex_c_l_evaluated": len(cl_eval_cells),
        "descriptive_c_l_upper_le_X": {
            "count": cl_le_count,
            "share_of_violation_cells": (cl_le_count / n) if n else None,
            "share_of_evaluated_c_l_cells": (cl_le_count / len(cl_eval_cells)) if cl_eval_cells else None,
        },
        "flores_s1_verdict": flores_s1.get("verdict"),
        "flores_s1_complete": flores_s1.get("complete"),
        "warnings": flores_s1.get("warnings", []),
    }
    return summary, cells


def s2_class(mae: float) -> str:
    return "stable" if mae <= 0.25 else ("unstable" if mae > 0.5 else "middle")


def s2_verdict(classes) -> str:
    classes = list(classes)
    n = len(classes)
    stable = sum(1 for c in classes if c == "stable")
    unstable = sum(1 for c in classes if c == "unstable")
    if n == 0:
        return "невизначено"
    if 3 * stable >= 2 * n:
        return "Стабільний"
    if 2 * unstable >= n:
        return "Нестабільний"
    return "невизначено"


def evaluate_s2(groups):
    """S2 (PLAN section 8): stability of rel_L = m_L * rel_EN, leave-one-config-out."""
    by_model, warnings = primary_groups(groups)
    pairs = []
    for model in sorted(by_model):
        g = by_model[model]
        tab = g["tab"]
        langs = sorted({l for c in tab for l in tab[c] if l != "eng"})
        for L in langs:
            harm = []
            for c in sorted(tab, key=lambda c: (c.rot, c.K, c.V)):
                re_row, rl_row = tab[c].get("eng"), tab[c].get(L)
                if not re_row or not rl_row:
                    continue
                en_lo, en, rl = _num(re_row.get("rel_lo")), _num(re_row.get("rel")), _num(rl_row.get("rel"))
                if not (_finite(en_lo) and _finite(en) and _finite(rl)):
                    continue
                if en_lo > 0.5 and en != 0:
                    inherited = core.is_inherited_v2lite(re_row.get("v2lite")) or core.is_inherited_v2lite(rl_row.get("v2lite"))
                    harm.append({"rot": c.rot, "K": c.K, "V": c.V, "config": c.name, "rel_en": en, "rel_l": rl,
                                 "ratio": rl / en, "en_lo": en_lo, "v2lite_inherited": bool(inherited)})
            rec = {"model": model, "weights": g["weights"], "device": g["device"], "lang": L,
                   "n_harmful_configs": len(harm),
                   "v2lite_inherited_configs": [h["config"] for h in harm if h["v2lite_inherited"]]}
            if len(harm) >= 3:
                ratios = np.array([h["ratio"] for h in harm], dtype=float)
                m_l = float(np.median(ratios))
                errs = []
                for i, h in enumerate(harm):
                    mhat = float(np.median(np.delete(ratios, i)))
                    pred = mhat * h["rel_en"]
                    fact = h["rel_l"]
                    e = abs(pred - fact) / abs(fact) if fact != 0 else float("inf")
                    errs.append(e)
                mae = float(np.median(errs))
                cls = s2_class(mae)
                rec.update(m_L=m_l, MAE_rel=mae, classification=cls, n_errors=len(errs))
                # descriptive rotation effect: m_L on rot-on vs rot-off harmful subsets (same configuration pairs)
                by_rot = {}
                for rot in ("on", "off"):
                    rr = [h["ratio"] for h in harm if h["rot"] == rot]
                    if rr:
                        by_rot[rot] = float(np.median(rr))
                rec["m_L_by_rot"] = by_rot
                rec["m_L_rot_changed"] = bool("on" in by_rot and "off" in by_rot
                                              and not math.isclose(by_rot["on"], by_rot["off"], rel_tol=1e-12, abs_tol=1e-12))
                paired = []
                by_cfg = {(h["rot"], h["K"], h["V"]): h for h in harm}
                for (rot, k, v), h in sorted(by_cfg.items()):
                    if rot == "on" and ("off", k, v) in by_cfg:
                        h2 = by_cfg[("off", k, v)]
                        paired.append({"K": k, "V": v, "ratio_on": h["ratio"], "ratio_off": h2["ratio"],
                                       "delta": h2["ratio"] - h["ratio"]})
                rec["paired_on_off_harmful"] = paired
            else:
                rec.update(classification="insufficient", MAE_rel=None, m_L=None)
            pairs.append(rec)
    valid = [p for p in pairs if p["classification"] in ("stable", "middle", "unstable")]
    stable = sum(1 for p in valid if p["classification"] == "stable")
    unstable = sum(1 for p in valid if p["classification"] == "unstable")
    n = len(valid)
    verdict = s2_verdict([p["classification"] for p in valid])
    changed = [p for p in valid if p.get("m_L_rot_changed")]
    summary = {
        "verdict": verdict, "n_pairs": n, "n_stable": stable, "n_unstable": unstable,
        "n_middle": sum(1 for p in valid if p["classification"] == "middle"),
        "n_pairs_insufficient": sum(1 for p in pairs if p["classification"] == "insufficient"),
        "stable_share": (stable / n) if n else None, "unstable_share": (unstable / n) if n else None,
        "descriptive_rotation": {
            "n_pairs_with_both_rot": sum(1 for p in valid if "on" in p.get("m_L_by_rot", {}) and "off" in p.get("m_L_by_rot", {})),
            "n_pairs_m_L_changed_by_rot": len(changed),
            "pairs_changed": [{"model": p["model"], "lang": p["lang"], "device": p["device"],
                               "m_on": p["m_L_by_rot"].get("on"), "m_off": p["m_L_by_rot"].get("off")} for p in changed],
        },
        "warnings": warnings,
    }
    return summary, pairs


def check_kv_bytes_pairs(groups, path) -> list[tuple[str, str]]:
    """Every (K, V) pair that enters a verdict must have at least one match=True row in kv_bytes_check.csv
    (PLAN section 2; T54 B-A6 item 2); a missing pair is a loud stop, not a silent pass."""
    needed = sorted({(str(r["K"]).lower(), str(r["V"]).lower())
                     for g in groups for c in g["tab"] for r in g["tab"][c].values()})
    p = pathlib.Path(path)
    if not p.exists():
        raise SystemExit(f"kv_bytes_check.csv not found at {p}; cannot check pairs {needed}")
    ok = set()
    with open(p, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if str(r.get("match", "")).strip().lower() in ("true", "1", "yes"):
                ok.add((str(r.get("K", "")).lower(), str(r.get("V", "")).lower()))
    missing = [x for x in needed if x not in ok]
    if missing:
        raise SystemExit(
            f"PLAN section 2 requires a llama_kv_cache check (match=True in {p}) for every (K,V) pair; missing {missing}. "
            f"Pairs in the input: {needed}. This is pending E13 data for grid G pairs; do not write verdicts before it.")
    return needed


def load_covariates(path) -> dict[str, dict]:
    out = {}
    if not path or not pathlib.Path(path).exists():
        return out
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tk = str(r.get("pretrain_tokens", "")).strip().lower()
            tokens = None if tk in ("", "unknown", "nan", "none") else _num(tk)
            if tokens is not None and not _finite(tokens):
                tokens = None
            params = _num(r.get("params"))
            out[r["model"]] = {"pretrain_tokens": tokens, "params": params if _finite(params) else None,
                               "tokens_scope": r.get("tokens_scope", ""), "tokens_source": r.get("tokens_source", ""),
                               "tokens_note": r.get("tokens_note", ""), "qk_norm": str(r.get("qk_norm", "")).strip().lower()}
    return out


def _source_rank(source: str) -> int:
    s = (source or "").lower()
    for i, p in enumerate(S3_SOURCE_PRIORITY):
        if p in s:
            return i
    return len(S3_SOURCE_PRIORITY)


def _pick_s3_candidate(groups, model: str, rot: str):
    cands = []
    for g in groups:
        if g["model"] != model:
            continue
        tab = g["tab"]
        cfg = Config(rot, "q4_0", "q4_0")
        en = tab.get(cfg, {}).get("eng")
        if en is None:
            continue
        uk = tab.get(cfg, {}).get("ukr")
        source = str(en.get("source", ""))
        cands.append((_source_rank(source), str(g.get("device", "")), source, g, en, uk))
    if not cands:
        return None, []
    cands.sort(key=lambda x: (x[0], x[1], x[2]))
    chosen = cands[0]
    listing = [{"source": c[2], "device": c[3].get("device"), "weights": c[3].get("weights"),
                "rank": c[0]} for c in cands]
    return chosen, listing


def evaluate_s3(groups, covariates, models=None, boot: int = 10000, seed: int = 0):
    """S3 (Q3, descriptive): Spearman between log(pretrain_tokens/params) and rel_EN / R_UK at q4_0/q4_0.

    Row selection (fixed before computing on real E13 data; see E13_REPORT for the proposed dated amendment A2):
    own E13 / T54 B-A6 rows > T53 > survey > C5; deterministic device/source tie break. Models whose pretrain token
    count is unknown are excluded (PLAN section 8).
    """
    if models is None:
        models = sorted({g["model"] for g in groups})
    cov = covariates
    points = []
    selection = {}
    for m in sorted(models):
        c = cov.get(m)
        if not c or c.get("pretrain_tokens") is None or not c.get("params"):
            continue
        x = math.log(c["pretrain_tokens"] / c["params"])
        for rot in ("on", "off"):
            chosen, cands = _pick_s3_candidate(groups, m, rot)
            selection[f"{m}/{rot}"] = cands
            if chosen is None:
                continue
            _, _, source, g, en, uk = chosen
            if not _finite(en.get("rel")):
                continue
            rel_en = _num(en["rel"])
            R_uk = _num(uk.get("R")) if uk is not None else float("nan")
            if uk is not None and not _finite(R_uk) and _finite(uk.get("rel")):
                R_uk = _num(uk["rel"]) - rel_en
            v2vals = [str(r.get("v2lite", "")) for r in (en, uk) if r is not None]
            points.append({"model": m, "weights": g["weights"], "device": g["device"], "rot": rot,
                           "source": source, "source_rank": _source_rank(source),
                           "v2lite": ",".join(sorted(set(v2vals))),
                           "v2lite_inherited": any(core.is_inherited_v2lite(v) for v in v2vals),
                           "log_tokens_per_param": x, "pretrain_tokens": c["pretrain_tokens"],
                           "params": c["params"], "qk_norm": c.get("qk_norm", ""),
                           "tokens_scope": c.get("tokens_scope", ""),
                           "rel_EN_q4_0_q4_0": rel_en,
                           "R_UK_q4_0_q4_0": R_uk if _finite(R_uk) else None})
    results = {}
    any_confirmed = False
    for rot in ("on", "off"):
        sub = [p for p in points if p["rot"] == rot]
        results[rot] = {}
        for target in ("rel_EN_q4_0_q4_0", "R_UK_q4_0_q4_0"):
            xs = [p["log_tokens_per_param"] for p in sub if p.get(target) is not None]
            ys = [p[target] for p in sub if p.get(target) is not None]
            rho, lo, hi = bootstrap_spearman(xs, ys, boot=boot, seed=seed)
            results[rot][target] = {"rho": None if not math.isfinite(rho) else rho,
                                    "lo": None if not math.isfinite(lo) else lo,
                                    "hi": None if not math.isfinite(hi) else hi, "n": len(xs)}
            if target == "rel_EN_q4_0_q4_0" and math.isfinite(lo) and lo > 0:
                any_confirmed = True
    n_data_rots = sum(1 for rot in ("on", "off") if results[rot]["rel_EN_q4_0_q4_0"]["n"] >= 3)
    if any_confirmed:
        verdict = "узгоджується з літературою"
    elif n_data_rots == 0:
        verdict = "не визначено (недостатньо моделей)"
    else:
        verdict = "не підтверджено (нижня межа CI ρ ≤ 0)"
    # descriptive QK-norm split (no verdict)
    qk_desc = {}
    for rot in ("on", "off"):
        sub = [p for p in points if p["rot"] == rot]
        groups_qk = {}
        for val in ("yes", "no", ""):
            ss = [p for p in sub if (p["qk_norm"] if p["qk_norm"] in ("yes", "no") else "") == val]
            if not ss:
                continue
            key = val or "unknown"
            r = bootstrap_spearman([p["log_tokens_per_param"] for p in ss if p.get("rel_EN_q4_0_q4_0") is not None],
                                   [p["rel_EN_q4_0_q4_0"] for p in ss if p.get("rel_EN_q4_0_q4_0") is not None],
                                   boot=min(boot, 1000), seed=seed)
            groups_qk[key] = {"models": [p["model"] for p in ss], "n": len(ss),
                              "rho_rel_EN": None if not math.isfinite(r[0]) else r[0],
                              "lo": None if not math.isfinite(r[1]) else r[1],
                              "hi": None if not math.isfinite(r[2]) else r[2]}
        qk_desc[rot] = groups_qk
    # optional descriptive single-device sensitivity (not a replacement for the registered analysis)
    single_dev = {}
    for rot in ("on", "off"):
        sub = [p for p in points if p["rot"] == rot]
        for target in ("rel_EN_q4_0_q4_0", "R_UK_q4_0_q4_0"):
            by_dev = {}
            for p in sub:
                if p.get(target) is not None:
                    by_dev.setdefault(p["device"], []).append(p)
            for dev, ss in sorted(by_dev.items()):
                if len(ss) >= 5:
                    rho, lo, hi = bootstrap_spearman([p["log_tokens_per_param"] for p in ss],
                                                     [p[target] for p in ss], boot=min(boot, 1000), seed=seed)
                    single_dev.setdefault(rot, {}).setdefault(target, {})[dev] = {
                        "n": len(ss), "models": [p["model"] for p in ss],
                        "rho": None if not math.isfinite(rho) else rho,
                        "lo": None if not math.isfinite(lo) else lo,
                        "hi": None if not math.isfinite(hi) else hi}
    summary = {"verdict": verdict, "confirmed": bool(any_confirmed), "bootstrap": boot, "seed": seed,
               "by_rot": results, "qk_norm_descriptive": qk_desc,
               "source_priority": list(S3_SOURCE_PRIORITY), "row_selection": selection,
               "single_device_descriptive": single_dev,
               "caveat": "S3 is descriptive, n is small; models are measured on the devices shown in points; no causality",
               "warnings": []}
    return summary, points


def _detect_nll_units(rows):
    ratios = []
    for r in rows:
        nt = _num(r.get("n_tokens"))
        nb = _num(r.get("nll_base"))
        if _finite(nt) and nt > 0 and _finite(nb):
            ratios.append(nb / nt)
    if not ratios:
        return None, None, 0
    # pooled sums give ~mean NLL per token (>0.5 nats in practice); per-token mean gives <<0.5 of n_tokens
    med = float(np.median(ratios))
    return ("pooled" if med > 0.5 else "per_token"), med, len(ratios)


def _resolve_nll_units(all_rows, declared):
    if isinstance(declared, str):
        declared = {"*": declared}
    keys = sorted({r.get("_file") or "*" for r in all_rows})
    units, detected = {}, {}
    for key in keys:
        sub = [r for r in all_rows if (r.get("_file") or "*") == key]
        det, med, n = _detect_nll_units(sub)
        dec = declared.get(key, declared.get("*"))
        if dec not in ("pooled", "per_token"):
            raise ValueError(f"no nll unit convention declared for {key!r}: {decl!r}")
        if det is not None and det != dec:
            raise ValueError(
                f"nll_base/nll convention mismatch in {key!r}: detected {det} (median nll_base/n_tokens={med:.4g}, "
                f"n={n}), declared {dec}. T54 B-A6 item 5 fixes pooled sums; the Colab E13-L script writes per-token "
                f"means (proposed E13L-A3). Pass --nll-units {det} for that file explicitly; no silent correction.")
        units[key] = dec
        detected[key] = {"detected": det, "median_nll_base_over_n_tokens": med, "n_rows": n}
    return units, detected


def evaluate_s4(groups, nll_units="pooled", sentences: int = ENTENCE, plot_dir=None, skip_figure: bool = False):
    """S4 (descriptive): table (+ optional figure) of rel_L and dnll_char at q8_0/q4_0 and q4_0/q4_0 (on/off)
    against kappa_L, fertility, alphabet and family; Japanese is marked one-off."""
    by_model, warnings = primary_groups(groups)
    all_rows = []
    for g in by_model.values():
        for c in g["tab"]:
            all_rows.extend(g["tab"][c].values())
    units_map, detected = _resolve_nll_units(all_rows, nll_units)
    unit_of = lambda r: units_map.get(r.get("_file") or "*", "pooled")  # noqa: E731
    records = []
    missing_base = []
    for model in sorted(by_model):
        g = by_model[model]
        tab = g["tab"]
        langs = sorted({l for c in tab for l in tab[c]})
        base_cfg = Config("na", *BASE)
        for L in langs:
            b = tab.get(base_cfg, {}).get(L)
            kappa = fertility = fertility_sent = None
            if b is None:
                missing_base.append((model, L))
            else:
                nt, nc, nb = _num(b.get("n_tokens")), _num(b.get("n_chars")), _num(b.get("nll_base"))
                if _finite(nt) and _finite(nc) and nc > 0:
                    fertility = nt / nc
                    fertility_sent = nt / sentences if sentences else None
                    if _finite(nb):
                        kappa = (nb / nc) if unit_of(b) == "pooled" else (nb * nt / nc)
            lm = LANG_META.get(L, dict(code=L, alphabet="?", family="?", one_off=False))
            for rot, k, v in S4_CONFIGS:
                c = Config(rot, k, v)
                row = tab.get(c, {}).get(L)
                if row is None:
                    continue
                rel = _num(row.get("rel"))
                dn = _num(row.get("dnll_char"))
                if not _finite(dn):
                    nll, nb, nt, nc = (_num(row.get(x)) for x in ("nll", "nll_base", "n_tokens", "n_chars"))
                    if all(_finite(x) for x in (nll, nb, nt, nc)) and nc > 0:
                        dn = ((nll - nb) if unit_of(row) == "pooled" else (nll - nb) * nt) / nc
                records.append({
                    "model": model, "weights": g["weights"], "device": g["device"], "lang": L,
                    "lang_code": lm["code"], "alphabet": lm["alphabet"], "language_family": lm["family"],
                    "one_off": lm["one_off"],
                    "rot": rot, "K": k, "V": v, "config": c.name,
                    "v2lite": str(row.get("v2lite", "")),
                    "v2lite_inherited": bool(core.is_inherited_v2lite(row.get("v2lite"))),
                    "rel": rel if _finite(rel) else None,
                    "rel_lo": _num(row.get("rel_lo")) if _finite(row.get("rel_lo")) else None,
                    "rel_hi": _num(row.get("rel_hi")) if _finite(row.get("rel_hi")) else None,
                    "R": _num(row.get("R")) if _finite(row.get("R")) else None,
                    "dnll_char": dn if _finite(dn) else None,
                    "dnll_char_lo": _num(row.get("dnll_char_lo")) if _finite(row.get("dnll_char_lo")) else None,
                    "dnll_char_hi": _num(row.get("dnll_char_hi")) if _finite(row.get("dnll_char_hi")) else None,
                    "kappa_L": kappa, "fertility_tokens_per_char": fertility,
                    "fertility_tokens_per_sentence": fertility_sent,
                    "n_tokens": int(_num(row.get("n_tokens"))) if _finite(row.get("n_tokens")) else None,
                    "n_chars": int(_num(row.get("n_chars"))) if _finite(row.get("n_chars")) else None,
                    "n_ctx": int(_num(row.get("n_ctx"))) if _finite(row.get("n_ctx")) else None,
                })
    records.sort(key=lambda r: (r["one_off"], r["model"], r["lang"], r["rot"], r["K"], r["V"]))
    figs = []
    if plot_dir is not None and not skip_figure and records:
        figs = _plot_s4(records, pathlib.Path(plot_dir))
    summary = {"n_rows": len(records), "n_models": len({r["model"] for r in records}),
               "n_languages": len({r["lang"] for r in records}),
               "nll_units_declared": units_map, "nll_units_detected": detected,
               "sentences_assumed": sentences, "missing_base": sorted({(m, l) for m, l in missing_base}),
               "figures": [str(x) for x in figs], "warnings": warnings,
               "one_off_languages": ["jpn"]}
    return summary, records


def _plot_s4(records, out_dir: pathlib.Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    alphabets = sorted({r["alphabet"] for r in records})
    cmap = {a: plt.get_cmap("tab20")(i % 20) for i, a in enumerate(alphabets)}
    # Figure 1: rel vs kappa, one panel per S4 configuration; Figure 2: dnll_char vs fertility
    for kind, ykey, xkey, fname in (
        ("rel", "rel", "kappa_L", "fig_e13_s4_rel_vs_kappa"),
        ("dnll", "dnll_char", "fertility_tokens_per_char", "fig_e13_s4_dnll_vs_fertility"),
    ):
        fig, axes = plt.subplots(2, 2, figsize=(10, 8), squeeze=False)
        for ax, (rot, k, v) in zip(axes.ravel(), S4_CONFIGS):
            sub = [r for r in records if r["rot"] == rot and r["K"] == k and r["V"] == v
                   and r[xkey] is not None and r[ykey] is not None]
            for a in alphabets:
                ss = [r for r in sub if r["alphabet"] == a]
                if ss:
                    ax.scatter([r[xkey] for r in ss], [r[ykey] for r in ss], s=26, alpha=0.8, label=a, color=cmap[a])
            for r in sub:
                if r["one_off"]:
                    ax.annotate("jpn (one-off)", (r[xkey], r[ykey]), fontsize=7)
            ax.set_title(f"{rot} {k}/{v}")
            ax.set_xlabel("$\\kappa_L$ (base NLL/char, f16/f16)" if xkey == "kappa_L" else "fertility (tokens/char)")
            ax.set_ylabel("rel_L (%)" if ykey == "rel" else "$\\Delta$NLL/char (nats)")
            ax.grid(alpha=0.25)
        if kind == "rel":
            handles = [plt.Line2D([0], [0], marker="o", lw=0, color=cmap[a], label=a) for a in alphabets]
            fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7)
        fig.tight_layout(rect=(0, 0.06 if kind == "rel" else 0, 1, 1))
        for ext in ("png", "pdf"):
            p = out_dir / f"{fname}.{ext}"
            fig.savefig(p, dpi=160)
            files.append(p)
        plt.close(fig)
    return files


def _write_csv(path, rows, fields=None):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="E13 S1-S4 analysis of section-6 CSV rows (no model is run)")
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--ntrex-csv", nargs="+", default=None, help="section-6 CSV with NTREX S1-V rows (separate from FLORES --csv)")
    ap.add_argument("--covariates", default=str(ROOT / "results" / "2026-12-20_e13" / "covariates.csv"))
    ap.add_argument("--out", default=str(ROOT / "results" / "2026-12-20_e13" / "analysis"))
    ap.add_argument("--weights", default="Q8_0")
    ap.add_argument("--x", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nll-units", nargs="+", choices=["pooled", "per_token"], default=None,
                    help="nll_base/nll convention: one value for all --csv files or one per --csv (default pooled, T54 B-A6)")
    ap.add_argument("--langs", nargs="+", default=None, help="main languages for S1 (default: registry main 8)")
    ap.add_argument("--kv-bytes-check", default=str(ROOT / "results" / "2026-12-20_e13" / "kv_bytes_check.csv"))
    ap.add_argument("--a1-meta", default=str(core.DEFAULT_A1_META),
                    help="ids_meta.json with A1 n_ctx per (model, language) for FLORES rows; empty disables the A3 n_ctx rule")
    ap.add_argument("--s1v-meta", default=str(ROOT / "results" / "2026-12-20_e13" / "s1v" / "meta.json"),
                    help="s1v/meta.json with A1-style n_ctx per (model, language) for NTREX rows (A4, no truncation)")
    ap.add_argument("--print-s1v-configs", action="store_true",
                    help="from FLORES --csv print the A4 NTREX S1-V configuration list (f16/f16 + distinct c_EN,c_L) and exit")
    ap.add_argument("--s1v-configs-out", default=None, help="optional path to also write the S1-V configuration list JSON")
    ap.add_argument("--skip-figure", action="store_true")
    a = ap.parse_args(argv)
    rows = []
    for p in a.csv:
        rr = load_rows(p)
        for r in rr:
            r["_file"] = str(p)
        rows.extend(rr)
    if not rows:
        raise SystemExit("no rows in the input CSV")
    a1 = core.load_a1_n_ctx(a.a1_meta) if a.a1_meta else {}
    main_langs = [norm_lang(x) for x in (a.langs or (REG.MAIN_LANGS if REG is not None else
                                                   ["eng", "deu", "ukr", "bul", "pol", "ces", "tur", "ell"]))]
    if a.print_s1v_configs:
        groups, _info = build_groups(rows, weights=a.weights, a1_meta=a1)
        if not groups:
            raise SystemExit("no FLORES rows survive the V1/V2-lite gates / weights filter / A3 n_ctx rule")
        cfg = s1v_configurations(groups, models=SET_G, langs=main_langs, xs=a.x)
        text = json.dumps(cfg, indent=1, ensure_ascii=False)
        if a.s1v_configs_out:
            pathlib.Path(a.s1v_configs_out).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    if a.nll_units is None:
        declared_units = "pooled"
    elif len(a.nll_units) == 1:
        declared_units = a.nll_units[0]
    elif len(a.nll_units) == len(a.csv):
        declared_units = dict(zip([str(p) for p in a.csv], a.nll_units))
    else:
        raise SystemExit("--nll-units needs one value or one per --csv file")
    groups, info = build_groups(rows, weights=a.weights, a1_meta=a1)
    if not groups:
        raise SystemExit("no rows survive the V1/V2-lite gates / weights filter / A3 n_ctx rule")
    checked_pairs = check_kv_bytes_pairs(groups, a.kv_bytes_check)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "plan": "results/2026-12-20_e13/PLAN.md (commit 8842de2, amendments A1-A4)",
        "inputs": {str(p): hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest() for p in a.csv},
        "weights_filter": a.weights, "gate_info": info,
        "kv_bytes_pairs_checked": [list(x) for x in checked_pairs],
        "warnings": ["no verdict is written without data; S1-S4 below use only rows that passed V1 and V2-lite (or pass_inherited) and the A3 n_ctx rule"],
    }
    g_models = list(SET_G)
    l_models = list(SET_L)
    if any(g["model"] in g_models for g in groups):
        s1g, cells = evaluate_s1(groups, g_models, main_langs, a.x)
        result["S1_set_G"] = s1g
        _write_csv(out / "s1_cells_set_G.csv", cells)
    if any(g["model"] in l_models for g in groups):
        s1l, cells_l = evaluate_s1(groups, l_models, main_langs, a.x)
        result["S1_set_L"] = s1l
        _write_csv(out / "s1_cells_set_L.csv", cells_l)
    if a.ntrex_csv:
        nrows = []
        for p in a.ntrex_csv:
            rr = load_rows(p)
            for r in rr:
                r["_file"] = str(p)
            nrows.extend(rr)
        if not nrows:
            raise SystemExit("no rows in the NTREX CSV")
        s1v_a1 = core.load_a1_n_ctx(a.s1v_meta) if a.s1v_meta else {}
        ngroups, ninfo = build_groups(nrows, weights=a.weights, a1_meta=s1v_a1)
        if not ngroups:
            raise SystemExit("no NTREX rows survive the V1/V2-lite gates / weights filter / A3 n_ctx rule")
        ntrex_checked_pairs = check_kv_bytes_pairs(ngroups, a.kv_bytes_check)
        s1v, vcells = evaluate_s1v(groups, ngroups, models=SET_G, langs=main_langs, xs=a.x)
        result["S1V"] = s1v
        result["ntrex_kv_bytes_pairs_checked"] = [list(x) for x in ntrex_checked_pairs]
        result["ntrex_gate_info"] = ninfo
        result["ntrex_inputs"] = {str(p): hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest() for p in a.ntrex_csv}
        _write_csv(out / "s1v_cells.csv", vcells)
    s2, pairs = evaluate_s2(groups)
    result["S2"] = s2
    _write_csv(out / "s2_pairs.csv", pairs)
    cov = load_covariates(a.covariates)
    s3_models = [m for m in {g["model"] for g in groups} if "S" in sets_of(m)]
    s3, points = evaluate_s3(groups, cov, models=s3_models, boot=a.boot, seed=a.seed)
    result["S3"] = s3
    _write_csv(out / "s3_models.csv", points)
    s4, records = evaluate_s4(groups, nll_units=declared_units, plot_dir=out, skip_figure=a.skip_figure)
    result["S4"] = s4
    _write_csv(out / "s4_table.csv", records)
    (out / "verdict_e13.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out / 'verdict_e13.json'} ({len(groups)} groups, {len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
