#!/usr/bin/env python3
"""Check a section-6 E13 CSV (+ n_ctx) before any analysis: format, gates, nll units, n_ctx rule, kv-bytes, coverage.

No verdict is computed here. Optional --gates-json summarizes a runner's gates report.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools" / "kvselect"))
sys.path.insert(0, str(ROOT / "scripts"))
from kvselect import core  # noqa: E402
import analyze_e13 as A  # noqa: E402

MAIN = {"eng", "deu", "ukr", "bul", "pol", "ces", "tur", "ell"}
EXT = {"fra", "kaz", "fin", "kat", "arb", "hin", "zho"}
ONE_OFF = {"jpn"}
GRID_C_PAIRS = {(k, v) for k, v in (("f16", "f16"), ("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "f16"),
                                   ("f16", "q4_0"), ("q4_0", "q4_0"))}
GRID_G_PAIRS = {("f16", "f16")} | {(k, v) for k in ("f16", "q8_0", "q5_1", "q4_0")
                                   for v in ("f16", "q8_0", "q5_1", "q4_0") if (k, v) != ("f16", "f16")}


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def expected_configs(pairs):
    out = [("na", "f16", "f16")]
    for k, v in sorted(pairs - {("f16", "f16")}):
        out += [("on", k, v), ("off", k, v)]
    return out


def check_csv(path, gates_json=None, kv_check=None, a1_meta=None, bytes_table=None, validation_json=None):
    p = pathlib.Path(path)
    raw = p.read_bytes()
    with p.open(newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        header = list(rd.fieldnames or [])
        rows = list(rd)
    expected_header = list(core.FIELDS)
    out = {
        "file": str(p), "sha256": hashlib.sha256(raw).hexdigest(), "n_rows": len(rows),
        "n_columns": len(header), "header": header,
        "format": {
            "expected_columns": expected_header,
            "missing_columns": [c for c in expected_header if c not in header],
            "extra_columns": [c for c in header if c not in expected_header],
            "order_matches_section6_plus_n_ctx": header == expected_header,
        },
    }
    keys = [(r.get("model"), r.get("weights"), r.get("device"), r.get("rot"), r.get("K"), r.get("V"), core.norm_lang(r.get("lang", "")))
            for r in rows]
    out["duplicates"] = len(keys) - len(set(keys))
    out["models"] = sorted({str(r.get("model", "")) for r in rows})
    out["weights"] = sorted({str(r.get("weights", "")) for r in rows})
    out["devices"] = sorted({str(r.get("device", "")) for r in rows})
    out["sources"] = sorted({str(r.get("source", "")) for r in rows})
    out["languages"] = sorted({core.norm_lang(str(r.get("lang", ""))) for r in rows})
    out["n_configs"] = len({(r.get("rot"), str(r.get("K", "")).lower(), str(r.get("V", "")).lower()) for r in rows})

    # Gates (A3.2 pass_inherited is equivalent to pass and marked).
    out["gates"] = {
        "v1_pass": sum(1 for r in rows if core.is_pass(r.get("v1"))),
        "v1_fail": sum(1 for r in rows if not core.is_pass(r.get("v1"))),
        "v2lite_pass": sum(1 for r in rows if core.is_pass(r.get("v2lite"))),
        "v2lite_pass_inherited": sum(1 for r in rows if core.is_inherited_v2lite(r.get("v2lite"))),
        "v2lite_fail": sum(1 for r in rows if not core.is_pass(r.get("v2lite"))),
        "all_rows_pass_both": all(core.is_pass(r.get("v1")) and core.is_pass(r.get("v2lite")) for r in rows),
    }

    # nll units (A3.3: pooled sums) and internal arithmetic.
    ratios = [_f(r.get("nll_base")) / _f(r.get("n_tokens")) for r in rows
              if _f(r.get("nll_base")) is not None and _f(r.get("n_tokens")) not in (None, 0)]
    med = sorted(ratios)[len(ratios) // 2] if ratios else None
    out["nll_units"] = {
        "median_nll_base_over_n_tokens": med,
        "detected": ("pooled" if med is not None and med > 0.5 else "per_token") if med is not None else None,
        "expected_per_a3_3": "pooled",
    }
    bad_rel, bad_dn, bad_ci, bad_R = [], [], [], []
    by_cfg = {}
    for r in rows:
        nb, n, nc, rel = _f(r.get("nll_base")), _f(r.get("nll")), _f(r.get("n_chars")), _f(r.get("rel"))
        if None not in (nb, n, rel) and nb not in (None, 0):
            if abs(100.0 * (n - nb) / nb - rel) > 1e-5:
                bad_rel.append({k: r.get(k) for k in ("model", "lang", "rot", "K", "V")})
        if None not in (nb, n, nc) and nc not in (None, 0) and _f(r.get("dnll_char")) is not None:
            if abs((n - nb) / nc - _f(r.get("dnll_char"))) > 1e-5:
                bad_dn.append({k: r.get(k) for k in ("model", "lang", "rot", "K", "V")})
        for c, lo, hi in (("rel", "rel_lo", "rel_hi"), ("dnll_char", "dnll_char_lo", "dnll_char_hi"),
                          ("R", "R_lo", "R_hi")):
            v, a, b = _f(r.get(c)), _f(r.get(lo)), _f(r.get(hi))
            if None not in (v, a, b) and not (a <= v + 1e-9 and v <= b + 1e-9):
                bad_ci.append({k: r.get(k) for k in ("model", "lang", "rot", "K", "V")} | {"field": c})
        by_cfg.setdefault((r.get("model"), r.get("weights"), r.get("device"), r.get("rot"),
                           str(r.get("K", "")).lower(), str(r.get("V", "")).lower()), {})[core.norm_lang(r.get("lang", ""))] = r
    for cfg, d in by_cfg.items():
        if "eng" not in d or _f(d["eng"].get("rel")) is None:
            continue
        re_ = _f(d["eng"]["rel"])
        for lang, r in d.items():
            rv = _f(r.get("R"))
            if rv is None:
                continue
            exp = 0.0 if lang == "eng" else _f(r.get("rel")) - re_
            if exp is None or abs(exp - rv) > 1e-4:
                bad_R.append({"model": r.get("model"), "lang": lang, "rot": cfg[3], "K": cfg[4], "V": cfg[5]})
    out["arithmetic"] = {
        "rel_from_nll_mismatches": len(bad_rel),
        "dnll_char_from_nll_mismatches": len(bad_dn),
        "ci_order_violations": len(bad_ci),
        "R_mismatches": len(bad_R),
    }

    # bytes per token against kv_bytes_per_model.csv if available.
    bp = pathlib.Path(bytes_table) if bytes_table else ROOT / "results" / "2026-12-20_e13" / "kv_bytes_per_model.csv"
    bytes_bad = []
    if bp.exists():
        table = {r["model"]: r for r in csv.DictReader(bp.open(encoding="utf-8"))}
        for r in rows:
            m = r.get("model")
            col = f"{str(r.get('K', '')).lower()}/{str(r.get('V', '')).lower()}"
            if m in table and col in table[m]:
                exp = _f(table[m][col])
                got = _f(r.get("bytes_per_token"))
                if exp is None or got is None or abs(exp - got) > 1e-6:
                    bytes_bad.append({"model": m, "lang": r.get("lang"), "pair": col, "expected": exp, "got": got})
    out["bytes_per_token"] = {"formula_mismatches": len(bytes_bad), "examples": bytes_bad[:5]}

    # A3.1 n_ctx rule and pair coverage.
    a1 = core.load_a1_n_ctx(a1_meta) if a1_meta else {}
    _keep, nrep = core.n_ctx_rule(core.load_rows(p), a1)
    out["n_ctx_rule"] = {
        "a1_meta": str(a1_meta) if a1_meta else None,
        "checks": nrep.get("checks", []),
        "n_rejected": len(nrep.get("rejected", [])),
        "rejected_reasons": sorted({x["reason"] for x in nrep.get("rejected", [])}),
        "n_accepted_missing_n_ctx_legacy": nrep.get("accepted_missing_n_ctx_legacy", 0),
        "unchecked_models": nrep.get("unchecked_models", []),
        "n_ctx_by_lang": {l: sorted({int(round(_f(r.get("n_ctx")))) for r in rows
                                     if core.norm_lang(r.get("lang", "")) == l and _f(r.get("n_ctx")) is not None})
                          for l in sorted({core.norm_lang(r.get("lang", "")) for r in rows})},
    }
    kp = pathlib.Path(kv_check) if kv_check else ROOT / "results" / "2026-12-20_e13" / "kv_bytes_check.csv"
    ok_pairs = set()
    if kp.exists():
        with kp.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if str(r.get("match", "")).strip().lower() in ("true", "1", "yes"):
                    ok_pairs.add((str(r.get("K", "")).lower(), str(r.get("V", "")).lower()))
    used_pairs = sorted({(str(r.get("K", "")).lower(), str(r.get("V", "")).lower()) for r in rows})
    missing_pairs = [p for p in used_pairs if p not in ok_pairs]
    out["kv_bytes_check"] = {"pairs_in_csv": used_pairs, "missing_match_true_pairs": missing_pairs,
                             "all_pairs_covered": not missing_pairs}

    # Coverage per model against its registry set (G->grid G main; S->grid C main; L->grid C all).
    coverage = {}
    for m in out["models"]:
        sets = A.sets_of(m)
        is_g = "G" in sets
        is_l = "L" in sets
        is_s = "S" in sets
        if not sets:
            coverage[m] = {"sets": [], "known_model": False}
            continue
        pairs = GRID_G_PAIRS if is_g else GRID_C_PAIRS
        exp_cfgs = expected_configs(pairs)
        exp_langs = set(MAIN) | (EXT | ONE_OFF if is_l else set())
        mr = [r for r in rows if r.get("model") == m and core.is_pass(r.get("v1")) and core.is_pass(r.get("v2lite"))]
        have_cfgs = {(str(r.get("rot")).lower(), str(r.get("K")).lower(), str(r.get("V")).lower()) for r in mr}
        have_langs = {core.norm_lang(r.get("lang", "")) for r in mr}
        have_cells = {(str(r.get("rot")).lower(), str(r.get("K")).lower(), str(r.get("V")).lower(),
                       core.norm_lang(r.get("lang", ""))) for r in mr}
        exp_cells = {(rot, k, v, l) for rot, k, v in exp_cfgs for l in exp_langs}
        coverage[m] = {
            "sets": sorted(sets),
            "expected_grid": "G" if is_g else "C",
            "expected_n_configs": len(exp_cfgs), "n_configs": len(have_cfgs),
            "expected_languages": sorted(exp_langs), "present_languages": sorted(have_langs),
            "missing_languages": sorted(exp_langs - have_langs),
            "missing_configs": [f"{k}/{v} rot-{rot}" if rot != "na" else f"{k}/{v}" for rot, k, v in exp_cfgs if (rot, k, v) not in have_cfgs],
            "n_expected_cells": len(exp_cells), "n_present_cells": len(have_cells & exp_cells),
            "complete_for_registry_set": have_cells >= exp_cells,
            "n_present_cells_outside_expected": len(have_cells - exp_cells),
        }
    out["coverage"] = coverage

    if gates_json:
        gp = pathlib.Path(gates_json)
        g = json.loads(gp.read_text(encoding="utf-8"))
        summary = {"file": str(gp), "sha256": hashlib.sha256(gp.read_bytes()).hexdigest()}
        if "v1" in g:
            summary["v1_all_pass"] = all(v == "pass" for v in g["v1"].values()) if isinstance(g["v1"], dict) else g["v1"]
        if "v2lite" in g:
            summary["v2lite_status"] = g["v2lite"].get("status")
            summary["v2lite_all_checks_ok"] = all(v.get("ok") for v in g["v2lite"].get("checks", {}).values())
        # survey gates_summary.json: {model: {v1: {lang: bool}, v2lite: "pass", v2_checks: {...}}}
        if "v1" not in g and "v2lite" not in g and g and all(isinstance(v, dict) and ("v1" in v or "v2lite" in v) for v in g.values()):
            per = {}
            for model, v in g.items():
                v1 = v.get("v1", {})
                v2c = v.get("v2_checks", {})
                per[model] = {
                    "v1_all_langs_true": all(bool(x) for x in v1.values()) if isinstance(v1, dict) else bool(v1),
                    "v1_n_languages": len(v1) if isinstance(v1, dict) else None,
                    "v2lite_status": v.get("v2lite"),
                    "v2_checks_all_ok": all(bool(x) for x in v2c.values()) if isinstance(v2c, dict) else None,
                    "v2_checks": v2c,
                }
            summary["models"] = per
            summary["v1_all_pass"] = all(x["v1_all_langs_true"] for x in per.values())
            summary["v2lite_all_pass"] = all(x["v2lite_status"] == "pass" for x in per.values())
            summary["v2lite_all_checks_ok"] = all(x["v2_checks_all_ok"] for x in per.values())
        for key in ("rotation_log_check", "base_f16_on_vs_off"):
            if key in g:
                summary[f"{key}_all_ok"] = all(v.get("ok") for v in g[key].values())
        if "n_ctx_check" in g:
            summary["n_ctx_check_all_ok"] = all(v.get("ok") for rot in g["n_ctx_check"].values() for v in rot.values())
            summary["n_ctx_check"] = g["n_ctx_check"]
            if summary["n_ctx_check_all_ok"]:
                out["n_ctx_rule"]["two_nctx_check_verified_via"] = "gates_json"
                out["n_ctx_rule"]["note"] = ("CSV n_ctx_rule checks are per-CSV (a single EN n_ctx bucket can make them not_applicable); "
                                             "the f16/f16 EN two-n_ctx check is reported as ok in gates_json")
        if "kv_bytes" in g:
            kb = g["kv_bytes"]
            if isinstance(kb, dict):
                summary["kv_bytes_all_ok"] = bool(kb.get("all_ok")) and all(r.get("ok") for r in kb.get("rows", []))
                summary["kv_bytes_rows"] = len(kb.get("rows", []))
        if "absent_rows" in g:
            summary["absent_rows"] = g["absent_rows"]
        if "rows" in g:
            summary["rows"] = g["rows"]
        out["gates_json"] = summary
    if validation_json:
        vp = pathlib.Path(validation_json)
        v = json.loads(vp.read_text(encoding="utf-8"))
        checks = v.get("checks", {})
        out["validation_json"] = {
            "file": str(vp), "sha256": hashlib.sha256(vp.read_bytes()).hexdigest(),
            "model": v.get("model"), "status": v.get("status"),
            "checks": {k: (val.get("ok") if isinstance(val, dict) else val) for k, val in checks.items()},
            "all_checks_ok": all(val.get("ok") for val in checks.values() if isinstance(val, dict)),
        }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Check an E13 section-6 (+n_ctx) CSV; no verdicts")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--gates-json", default=None)
    ap.add_argument("--validation-json", default=None)
    ap.add_argument("--kv-bytes-check", default=str(ROOT / "results" / "2026-12-20_e13" / "kv_bytes_check.csv"))
    ap.add_argument("--bytes-table", default=str(ROOT / "results" / "2026-12-20_e13" / "kv_bytes_per_model.csv"))
    ap.add_argument("--a1-meta", default=str(core.DEFAULT_A1_META))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = check_csv(a.csv, a.gates_json, a.kv_bytes_check, a.a1_meta, a.bytes_table, a.validation_json)
    text = json.dumps(res, indent=1, ensure_ascii=False)
    if a.out:
        pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
