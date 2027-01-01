#!/usr/bin/env python3
"""Post-unblinding comparison of blind recounts against core flips/effects.csv and ds @ e8940a00.

Reads frozen blind outputs in this directory without modifying them.
"""
from __future__ import annotations

import csv
import io
import json
import math
import pathlib
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = DIR.parents[2]
sys.path.insert(0, str(DIR))
import recount_conf_kl as rck  # noqa: E402

REV_CORE = "817032ca"
REV_DS = "e8940a00"


def git_show(rev: str, path: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "show", f"{rev}:{path}"],
        text=True,
    )


def compare_flips() -> Dict[str, object]:
    core_rows = list(csv.DictReader(io.StringIO(git_show(REV_CORE, "results/2026-12-22_support/flips/effects.csv"))))
    blind = json.loads((DIR / "flips_recount.json").read_text(encoding="utf-8"))
    blind_map = {}
    for r in blind["records"]:
        blind_map[(r["kind"], r["pair"], r["corpus"], r["scheme"])] = r

    pair_alias = {
        "4B": "4b",
        "9B": "9b",
        "Mistral-7B": "mistral_leolm",
        "Mistral-7B, second German": "mistral_occiglot",
        "Occiglot": "mistral_occiglot",
        "Mistral-Occiglot": "mistral_occiglot",
        "Llama-2-7B": "llama2",
    }

    matched_pts = 0
    max_pt_diff = 0.0
    max_ci_diff = 0.0
    max_pl_diff = 0.0
    mismatches: List[Dict[str, object]] = []
    unmapped_core: List[str] = []

    seen_keys = set()
    for cr in core_rows:
        what = cr["what"]
        kind = "cache" if what == "cache" else "weights"
        p_raw = cr["pair"]
        if p_raw not in pair_alias:
            unmapped_core.append(f"{what}:{p_raw}:{cr['corpus']}:{cr['levels']}")
            continue
        p = pair_alias[p_raw]
        if kind == "weights" and p == "mistral_leolm":
            p = "mistral_leolm_da13"
        scheme = cr["levels"]
        if kind == "weights" and scheme.startswith("u"):
            scheme = "w" + scheme[1:]
        key = (kind, p, cr["corpus"], scheme)
        if key not in blind_map:
            unmapped_core.append(str(key))
            continue
        br = blind_map[key]
        unit = cr["unit"]
        term = cr["term"]
        if term not in ("mean", "ratio"):
            continue
        seen_keys.add(key)

        c_pt = float(cr["point"])
        c_lo = float(cr["lo95"])
        c_hi = float(cr["hi95"])
        c_pl_raw = float(cr["placebo"]) if cr["placebo"] else None
        c_pl = None if (c_pl_raw is None or not math.isfinite(c_pl_raw)) else c_pl_raw
        c_pp = cr["placebo_pair"]

        if term == "mean" and unit == "token":
            b_stat = br["effect_per_token_pp"]
            b_pl = br["placebo"]["per_token_pp"]["fixed_pair_ci"]["point"] if br["placebo"]["available"] else None
            b_pp = "-".join(sorted(br["placebo"]["per_token_pp"]["argmax_pair"])) if br["placebo"]["available"] else ""
        elif term == "mean" and unit == "text":
            b_stat = br["effect_per_100eng_pp"]
            b_pl = br["placebo"]["per_100eng_pp"]["fixed_pair_ci"]["point"] if br["placebo"]["available"] else None
            b_pp = "-".join(sorted(br["placebo"]["per_100eng_pp"]["argmax_pair"])) if br["placebo"]["available"] else ""
        elif term == "ratio":
            b_stat = br["ratio_per_token_own_over_sib"]
            b_pl = br["placebo"]["per_token_ratio_own_over_sib"]["fixed_pair_min_ci"]["point"] if br["placebo"]["available"] else None
            b_pp = "-".join(sorted(br["placebo"]["per_token_ratio_own_over_sib"]["argmin_pair"])) if br["placebo"]["available"] else ""
        else:
            continue

        d_pt = abs(b_stat["point"] - c_pt)
        d_lo = abs(b_stat["lo"] - c_lo)
        d_hi = abs(b_stat["hi"] - c_hi)
        max_pt_diff = max(max_pt_diff, d_pt)
        max_ci_diff = max(max_ci_diff, d_lo, d_hi)
        matched_pts += 1

        if d_pt > 0.0015 or d_lo > 0.03 or d_hi > 0.03:
            mismatches.append({
                "key": key, "unit": unit, "term": term,
                "core": (c_pt, c_lo, c_hi),
                "blind": (b_stat["point"], b_stat["lo"], b_stat["hi"]),
                "diffs": (d_pt, d_lo, d_hi),
            })

        if c_pl is not None and b_pl is not None:
            d_pl = abs(b_pl - c_pl)
            max_pl_diff = max(max_pl_diff, d_pl)
            c_pp_norm = "-".join(sorted(c_pp.split("-"))) if c_pp else ""
            if d_pl > 0.0015 or c_pp_norm != b_pp:
                mismatches.append({
                    "type": "placebo", "key": key, "unit": unit, "term": term,
                    "core_pl": (c_pl, c_pp),
                    "blind_pl": (b_pl, b_pp),
                    "diff": d_pl,
                })
        elif (c_pl is None) != (b_pl is None):
            mismatches.append({
                "type": "placebo_avail", "key": key, "unit": unit, "term": term,
                "core_pl": c_pl, "blind_pl": b_pl,
            })

    core_pairs_seen = sorted({(r["what"], r["pair"], r["corpus"], r["levels"]) for r in core_rows})
    return {
        "core_total_rows": len(core_rows),
        "core_unique_groups": len(core_pairs_seen),
        "matched_groups": len(seen_keys),
        "matched_mean_ratio_cells": matched_pts,
        "blind_only_groups": sorted(str(k) for k in set(blind_map) - seen_keys),
        "unmapped_core": sorted(set(unmapped_core)),
        "max_pt_diff": max_pt_diff,
        "max_ci_diff": max_ci_diff,
        "max_pl_diff": max_pl_diff,
        "mismatches": mismatches,
    }


def _attach_raw_fp_p2(bucket: str, mdir: str, data: rck.ModelData, corpus: str, langs: Tuple[str, ...]) -> Tuple[rck.ModelData, bool]:
    out = {k: dict(v) for k, v in data.items()}
    n_match_all = True
    for lang in langs:
        path = f"results/2026-12-22_{bucket}/data/{mdir}/{corpus}_{lang}.csv"
        rows = list(csv.DictReader(io.StringIO(git_show(REV_CORE, path))))
        fp = {int(r["window"]): (float(r["n"]), float(r["p2_sum"])) for r in rows if r.get("scheme") == "fp"}
        if len(fp) != rck.N_WINDOWS:
            raise ValueError(f"Expected 32 fp rows in {path}, got {len(fp)}")
        n_fp = np.array([fp[w][0] for w in range(rck.N_WINDOWS)], dtype=np.float64)
        p2 = np.array([fp[w][1] for w in range(rck.N_WINDOWS)], dtype=np.float64)
        for L in rck.LEVELS:
            k = (corpus, lang, f"u{L}")
            if not np.array_equal(n_fp, out[k]["n"]):
                n_match_all = False
            out[k]["p2_sum"] = p2
    return out, n_match_all


def cross_check_table_a_extensions(ds_rows: List[Dict[str, str]]) -> Dict[str, object]:
    """Cross-check ds Table A methodological/source extensions without modifying frozen blind files."""
    C = rck.make_boot_counts(np.random.default_rng(rck.SEED), rck.N_WINDOWS, rck.B_DRAWS)
    ds_map = {(r["pair_id"], r["domain"], r["corpus"]): r for r in ds_rows}

    c7a, p7a = rck.load_old_cache("support", "bielik-7b.legacy32")
    c7_occ, p7_occ = rck.load_old_cache("support", "occiglot-7b.legacy32")
    cl2a, pl2a = rck.load_old_cache("support", "qra-7b.legacy32")
    cl2b, pl2b = rck.load_old_cache("support", "leolm-llama2-7b.legacy32")

    da20_pl = rck.load_p2_window_csv(rck.REV_DA20, "results/2026-12-24_agy/da20/pllum-8b/windows.csv", "u", {"ntrex": "ntrex", "wmt24pp": "wmt24pp"})
    da20_kr = rck.load_p2_window_csv(rck.REV_DA20, "results/2026-12-24_agy/da20/krikri-8b/windows.csv", "u", {"ntrex": "ntrex", "wmt24pp": "wmt24pp"})
    da21_de = rck.load_p2_window_csv(rck.REV_DA21, "results/2026-12-24_agy/da21/qwen3-8b-de/windows.csv", "u", {"ntrex": "ntrex", "wmt24pp": "wmt24pp"})
    da21_fr = rck.load_p2_window_csv(rck.REV_DA21, "results/2026-12-24_agy/da21/qwen3-8b-fr/windows.csv", "u", {"ntrex": "ntrex", "wmt24pp": "wmt24pp"})

    checks: List[Dict[str, object]] = []

    def add_check(ds_id: str, domain: str, corpus: str, res: Dict[str, object], extra: Optional[Dict[str, object]] = None) -> None:
        dr = ds_map[(ds_id, domain, corpus)]
        d_raw = abs(float(dr["effect_before"]) - res["raw"]["point"])
        d_adj = abs(float(dr["effect_after"]) - res["adjusted"]["point"])
        d_ci = max(
            abs(float(dr["lo_before"]) - res["raw"]["lo"]),
            abs(float(dr["hi_before"]) - res["raw"]["hi"]),
            abs(float(dr["lo_after"]) - res["adjusted"]["lo"]),
            abs(float(dr["hi_after"]) - res["adjusted"]["hi"]),
        )
        entry: Dict[str, object] = {
            "key": [ds_id, domain, corpus],
            "method": res["measure"],
            "p2_source": res["p2_source"],
            "raw_ds": float(dr["effect_before"]),
            "raw_recheck": res["raw"]["point"],
            "raw_diff": d_raw,
            "adj_ds": float(dr["effect_after"]),
            "adj_recheck": res["adjusted"]["point"],
            "adj_diff": d_adj,
            "max_ci_diff": d_ci,
        }
        if extra:
            entry.update(extra)
        checks.append(entry)

    # 1. Raw cache fp p2_sum for Occiglot (NTREX, WMT24++) and Llama-2 (WMT24++)
    for corpus in ("ntrex", "wmt24pp"):
        occ_fp, n_ok = _attach_raw_fp_p2("support", "occiglot-7b.legacy32", c7_occ, corpus, ("eng", "pol", "deu"))
        res = rck.eval_conf_pair("mistral_occiglot", "cache", corpus, "u", "delta16", False, c7a, occ_fp, "pol", "deu", C, p7a, p7_occ)
        add_check("mistral-occiglot", "cache", corpus, res, {"fp_n_equals_u_n": n_ok})

    l2a_fp, na = _attach_raw_fp_p2("support", "qra-7b.legacy32", cl2a, "wmt24pp", ("eng", "pol", "deu"))
    l2b_fp, nb = _attach_raw_fp_p2("support", "leolm-llama2-7b.legacy32", cl2b, "wmt24pp", ("eng", "pol", "deu"))
    res = rck.eval_conf_pair("llama2", "cache", "wmt24pp", "u", "delta16", False, l2a_fp, l2b_fp, "pol", "deu", C, pl2a, pl2b)
    add_check("llama2", "cache", "wmt24pp", res, {"fp_n_equals_u_n": na and nb})

    # 2. delta16 cross-check for da20 and da21 (blind run used half_log2_ratio)
    for corpus in ("ntrex", "wmt24pp"):
        res20 = rck.eval_conf_pair("da20_pllum_krikri", "cache", corpus, "u", "delta16", False, da20_pl, da20_kr, "pol", "ell", C)
        add_check("da20", "cache", corpus, res20)
        res21 = rck.eval_conf_pair("da21_qwen3_cot_sft", "cache", corpus, "u", "delta16", False, da21_de, da21_fr, "deu", "fra", C)
        add_check("da21", "cache", corpus, res21)

    return {
        "n_checks": len(checks),
        "max_raw_diff": max(c["raw_diff"] for c in checks),
        "max_adj_diff": max(c["adj_diff"] for c in checks),
        "max_ci_diff": max(c["max_ci_diff"] for c in checks),
        "checks": checks,
    }


def compare_table_a() -> Dict[str, object]:
    ds_rows = list(csv.DictReader(io.StringIO(git_show(REV_DS, "results/2026-12-25_ds/conf_sens_kl/table_a_confidence_adjustment.csv"))))
    blind = json.loads((DIR / "conf_kl_recount.json").read_text(encoding="utf-8"))
    bmap = {(r["pair"], r["kind"], r["corpus"]): r for r in blind["table_a"]}
    pair_alias = {
        "4b": "4b",
        "9b": "9b",
        "mistral-leolm": "mistral_leolm",
        "mistral-occiglot": "mistral_occiglot",
        "llama2": "llama2",
        "da20": "da20_pllum_krikri",
        "da21": "da21_qwen3_cot_sft",
        "da16": "da16_controlled_1b",
    }

    matched_raw = 0
    matched_adj = 0
    max_raw_pt = 0.0
    max_adj_pt = 0.0
    max_ci = 0.0
    diffs: List[Dict[str, object]] = []
    for dr in ds_rows:
        key = (pair_alias[dr["pair_id"]], dr["domain"], dr["corpus"])
        br = bmap.get(key)
        if br is None:
            diffs.append({"type": "ds_only_no_data", "key": key, "ds_p2_source": dr["p2_source"]})
            continue
        if not dr["effect_before"]:
            diffs.append({"type": "ds_empty", "key": key})
            continue
        ds_rb = (float(dr["effect_before"]), float(dr["lo_before"]), float(dr["hi_before"]))
        b_rb = (br["raw"]["point"], br["raw"]["lo"], br["raw"]["hi"])
        d_raw = abs(ds_rb[0] - b_rb[0])
        if br["measure"] == "delta16":
            max_raw_pt = max(max_raw_pt, d_raw)
            max_ci = max(max_ci, abs(ds_rb[1] - b_rb[1]), abs(ds_rb[2] - b_rb[2]))
            matched_raw += 1
        else:
            diffs.append({
                "type": "measure_diff", "key": key,
                "ds_measure": dr["measure"], "blind_measure": br["measure"],
                "ds_raw": ds_rb[0], "blind_raw": b_rb[0],
                "ds_adj": float(dr["effect_after"]) if dr["effect_after"] else None,
                "blind_adj": br["adjusted"]["point"] if br["adjusted"] else None,
            })
            continue

        if dr["effect_after"] and br["adjusted"] is not None:
            ds_ab = (float(dr["effect_after"]), float(dr["lo_after"]), float(dr["hi_after"]))
            b_ab = (br["adjusted"]["point"], br["adjusted"]["lo"], br["adjusted"]["hi"])
            d_adj = abs(ds_ab[0] - b_ab[0])
            max_adj_pt = max(max_adj_pt, d_adj)
            max_ci = max(max_ci, abs(ds_ab[1] - b_ab[1]), abs(ds_ab[2] - b_ab[2]))
            matched_adj += 1
            if d_raw > 1e-6 or d_adj > 1e-6:
                diffs.append({"type": "point_diff", "key": key, "d_raw": d_raw, "d_adj": d_adj})
        elif bool(dr["effect_after"]) != (br["adjusted"] is not None):
            diffs.append({
                "type": "p2_availability_diff", "key": key,
                "ds_p2_source": dr["p2_source"], "ds_after": dr["effect_after"],
                "blind_p2_source": br["p2_source"],
            })

    return {
        "ds_rows": len(ds_rows),
        "matched_delta16_raw": matched_raw,
        "matched_delta16_adj": matched_adj,
        "max_delta16_raw_pt_diff": max_raw_pt,
        "max_delta16_adj_pt_diff": max_adj_pt,
        "max_delta16_ci_diff": max_ci,
        "extensions_cross_check": cross_check_table_a_extensions(ds_rows),
        "diffs": diffs,
    }


def compare_table_b() -> Dict[str, object]:
    ds_rows = list(csv.DictReader(io.StringIO(git_show(REV_DS, "results/2026-12-25_ds/conf_sens_kl/table_b_kl_nats.csv"))))
    blind = json.loads((DIR / "conf_kl_recount.json").read_text(encoding="utf-8"))
    pair_alias = {
        "4b": "4b",
        "9b": "9b",
        "mistral-leolm": "mistral_leolm",
        "mistral-occiglot": "mistral_occiglot",
        "llama2": "llama2",
        "da20": "da20_pllum_krikri",
        "da21": "da21_qwen3_cot_sft",
        "da16": "da16_controlled_1b",
    }
    bmap = {
        (r["pair"], r["kind"], r["corpus"], int(r["level"]), r["model"], r["lang"]): r
        for r in blind["table_b"]
    }
    matched = 0
    ds_na = 0
    max_tok_diff = 0.0
    max_100en_diff = 0.0
    diffs: List[Dict[str, object]] = []
    seen = set()
    for dr in ds_rows:
        p = pair_alias[dr["pair_id"]]
        m = dr["model"]
        if m == "base" and p == "da16_controlled_1b":
            m = "llama-3.2-1b"
        key = (p, dr["domain"], dr["corpus"], int(dr["levels"]), m, dr["language"])
        if dr["kl_per_token_nats"] in ("", "немає даних"):
            ds_na += 1
            if key in bmap:
                diffs.append({"type": "ds_na_blind_present", "key": key})
            continue
        if key not in bmap:
            diffs.append({"type": "ds_present_blind_missing", "key": key})
            continue
        seen.add(key)
        br = bmap[key]
        dt = abs(float(dr["kl_per_token_nats"]) - br["kl_per_token_nats"])
        de = abs(float(dr["kl_per_100_en_tokens_nats"]) - br["kl_per_100_en_tokens_nats"])
        max_tok_diff = max(max_tok_diff, dt)
        max_100en_diff = max(max_100en_diff, de)
        matched += 1
        if dt > 1e-9 or de > 1e-7:
            diffs.append({"type": "val_diff", "key": key, "dt": dt, "de": de})
    blind_only = sorted(str(k) for k in set(bmap) - seen)
    return {
        "ds_total_rows": len(ds_rows),
        "ds_na_rows": ds_na,
        "matched_rows": matched,
        "max_kl_per_token_diff": max_tok_diff,
        "max_kl_per_100en_diff": max_100en_diff,
        "blind_only_count": len(blind_only),
        "blind_only_sample": blind_only[:12],
        "diffs": diffs,
    }


def main() -> None:
    out = {
        "flips": compare_flips(),
        "table_a": compare_table_a(),
        "table_b": compare_table_b(),
    }
    (DIR / "comparison.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
