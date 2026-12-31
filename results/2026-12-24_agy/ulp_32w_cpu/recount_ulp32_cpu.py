#!/usr/bin/env python3
"""Blind independent 32-window ULP perturbation recount for Qra-1b and OLMo-2-1B.

Uses only the Python standard library (zero imports from ds, core, or
scripts/bits_*). Descriptive only: no threshold and no verdict.

Usage:
    python3 recount_ulp32_cpu.py --selftest
    python3 recount_ulp32_cpu.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import pathlib
import statistics
from typing import Dict, List, Mapping, Sequence, Tuple

DIR = pathlib.Path(__file__).resolve().parent

MODELS: Tuple[Tuple[str, str, str], ...] = (
    ("qra-1b", "e2c5f99cc8207336f1b7eb25b94aba30c54643c6", "OPI-PG/Qra-1b"),
    ("olmo-2-1b", "87f53c96242b026f6875a1b454a07cd48bce7a7a", "allenai/OLMo-2-0425-1B"),
)
CORPUS = "ntrex"
SCHEME = "u16"
REF_LANG = "eng"
NON_ENG_LANGS: Tuple[str, ...] = ("ukr", "deu", "pol", "ces", "bul", "tur", "ell")
ALL_LANGS: Tuple[str, ...] = (REF_LANG,) + NON_ENG_LANGS
SEEDS: Tuple[int, ...] = (0, 1, 2, 3, 4)
ORIG_VARIANT = "orig"
PERT_VARIANTS: Tuple[str, ...] = tuple(f"step_alt_s{s}" for s in SEEDS)
ALL_VARIANTS: Tuple[str, ...] = (ORIG_VARIANT,) + PERT_VARIANTS
N_WINDOWS = 32

DataMap = Dict[Tuple[str, str, int], Tuple[float, float]]


def parse_sha256sums(path: pathlib.Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(None, 1)
        out[rel.strip()] = digest.strip()
    return out


def verify_and_load_csv(
    model_dir: pathlib.Path,
    model: str,
) -> Tuple[DataMap, str, str]:
    rel_csv = f"raw/ulp_windows/{model}/{CORPUS}/windows_ulp.csv"
    sums = parse_sha256sums(model_dir / "sha256sums.txt")
    if rel_csv not in sums:
        raise ValueError(f"Missing {rel_csv} in {model_dir / 'sha256sums.txt'}")
    expected_sha = sums[rel_csv]
    raw = (model_dir / rel_csv).read_bytes()
    got_sha = hashlib.sha256(raw).hexdigest()
    if got_sha != expected_sha:
        raise ValueError(f"SHA-256 mismatch for {model}/{rel_csv}: {got_sha} != {expected_sha}")

    out: DataMap = {}
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    for row in reader:
        if row["model"] != model or row["corpus"] != CORPUS or row["scheme"] != SCHEME:
            raise ValueError(f"Unexpected row metadata for {model}: {row}")
        lang = row["lang"]
        var = row["variant"]
        wi = int(row["window"])
        n_val = float(row["n"])
        kl_val = float(row["kl_sum"])
        if lang not in ALL_LANGS or var not in ALL_VARIANTS or not (0 <= wi < N_WINDOWS):
            raise ValueError(f"Unexpected grid coordinate for {model}: {row}")
        if not (math.isfinite(n_val) and math.isfinite(kl_val) and n_val > 0.0 and kl_val > 0.0):
            raise ValueError(f"Non-finite or non-positive n/kl_sum for {model}: {row}")
        key = (var, lang, wi)
        if key in out:
            raise ValueError(f"Duplicate key for {model}: {key}")
        out[key] = (n_val, kl_val)

    expected_count = len(ALL_VARIANTS) * len(ALL_LANGS) * N_WINDOWS
    if len(out) != expected_count:
        raise ValueError(f"Incomplete grid for {model}: {len(out)} != {expected_count}")

    # Verify identical token count n across all variants for every (lang, window).
    for lang in ALL_LANGS:
        for wi in range(N_WINDOWS):
            n_ref = out[(ORIG_VARIANT, lang, wi)][0]
            for var in PERT_VARIANTS:
                n_var = out[(var, lang, wi)][0]
                if n_var != n_ref:
                    raise ValueError(
                        f"Token count mismatch for {model} {lang} w={wi} {var}: {n_var} != {n_ref}"
                    )

    return out, got_sha, rel_csv


def delta_bits(kl_lang: float, kl_eng: float) -> float:
    return 0.5 * math.log2(kl_lang / kl_eng)


def analyze_dataset(
    data: DataMap,
    langs: Sequence[str] = NON_ENG_LANGS,
    seeds: Sequence[int] = SEEDS,
    n_windows: int = N_WINDOWS,
) -> Dict[str, object]:
    # Helper for mean KL per token and raw KL sum over a set of windows.
    def agg_kl(var: str, lang: str, windows: Sequence[int]) -> Tuple[float, float]:
        n_sum = 0.0
        kl_sum = 0.0
        for wi in windows:
            nv, kv = data[(var, lang, wi)]
            n_sum += nv
            kl_sum += kv
        return kl_sum / n_sum, kl_sum

    all_w = tuple(range(n_windows))
    max_n_invariance_sum = 0.0
    max_n_invariance_win = 0.0

    # 1. 32-window sums & 2. Window 0 only
    sum_pairs: List[Dict[str, object]] = []
    w0_pairs: List[Dict[str, object]] = []
    sum_by_lang: Dict[str, List[Dict[str, object]]] = {l: [] for l in langs}
    w0_by_lang: Dict[str, List[Dict[str, object]]] = {l: [] for l in langs}

    # 3. Individual windows (lang, seed, w)
    win_triples: List[Dict[str, object]] = []
    win_by_lang: Dict[str, List[Dict[str, object]]] = {l: [] for l in langs}
    win_by_pair: Dict[Tuple[str, int], List[Dict[str, object]]] = {}
    win_by_w: Dict[int, List[float]] = {w: [] for w in all_w}

    eng_sum_orig_mean, eng_sum_orig_raw = agg_kl(ORIG_VARIANT, REF_LANG, all_w)
    eng_w0_orig_mean, eng_w0_orig_raw = agg_kl(ORIG_VARIANT, REF_LANG, (0,))

    for lang in langs:
        lang_sum_orig_mean, lang_sum_orig_raw = agg_kl(ORIG_VARIANT, lang, all_w)
        lang_w0_orig_mean, lang_w0_orig_raw = agg_kl(ORIG_VARIANT, lang, (0,))
        d_sum_orig = delta_bits(lang_sum_orig_mean, eng_sum_orig_mean)
        d_sum_orig_raw = delta_bits(lang_sum_orig_raw, eng_sum_orig_raw)
        d_w0_orig = delta_bits(lang_w0_orig_mean, eng_w0_orig_mean)
        d_w0_orig_raw = delta_bits(lang_w0_orig_raw, eng_w0_orig_raw)

        for seed in seeds:
            var = f"step_alt_s{seed}"
            eng_sum_pert_mean, eng_sum_pert_raw = agg_kl(var, REF_LANG, all_w)
            lang_sum_pert_mean, lang_sum_pert_raw = agg_kl(var, lang, all_w)
            d_sum_pert = delta_bits(lang_sum_pert_mean, eng_sum_pert_mean)
            d_sum_pert_raw = delta_bits(lang_sum_pert_raw, eng_sum_pert_raw)
            diff_sum = d_sum_pert - d_sum_orig
            diff_sum_raw = d_sum_pert_raw - d_sum_orig_raw
            max_n_invariance_sum = max(max_n_invariance_sum, abs(diff_sum - diff_sum_raw))

            sum_rec = {
                "lang": lang,
                "seed": seed,
                "delta_orig": d_sum_orig,
                "delta_pert": d_sum_pert,
                "delta_diff": diff_sum,
                "abs_delta_diff": abs(diff_sum),
            }
            sum_pairs.append(sum_rec)
            sum_by_lang[lang].append(sum_rec)

            eng_w0_pert_mean, eng_w0_pert_raw = agg_kl(var, REF_LANG, (0,))
            lang_w0_pert_mean, lang_w0_pert_raw = agg_kl(var, lang, (0,))
            d_w0_pert = delta_bits(lang_w0_pert_mean, eng_w0_pert_mean)
            d_w0_pert_raw = delta_bits(lang_w0_pert_raw, eng_w0_pert_raw)
            diff_w0 = d_w0_pert - d_w0_orig
            diff_w0_raw = d_w0_pert_raw - d_w0_orig_raw
            max_n_invariance_win = max(max_n_invariance_win, abs(diff_w0 - diff_w0_raw))

            w0_rec = {
                "lang": lang,
                "seed": seed,
                "delta_orig": d_w0_orig,
                "delta_pert": d_w0_pert,
                "delta_diff": diff_w0,
                "abs_delta_diff": abs(diff_w0),
            }
            w0_pairs.append(w0_rec)
            w0_by_lang[lang].append(w0_rec)

            pair_recs: List[Dict[str, object]] = []
            for wi in all_w:
                ew_om, ew_or = agg_kl(ORIG_VARIANT, REF_LANG, (wi,))
                lw_om, lw_or = agg_kl(ORIG_VARIANT, lang, (wi,))
                ew_pm, ew_pr = agg_kl(var, REF_LANG, (wi,))
                lw_pm, lw_pr = agg_kl(var, lang, (wi,))
                dw_orig = delta_bits(lw_om, ew_om)
                dw_pert = delta_bits(lw_pm, ew_pm)
                dw_diff = dw_pert - dw_orig
                dw_diff_raw = delta_bits(lw_pr, ew_pr) - delta_bits(lw_or, ew_or)
                max_n_invariance_win = max(max_n_invariance_win, abs(dw_diff - dw_diff_raw))
                wrec = {
                    "lang": lang,
                    "seed": seed,
                    "window": wi,
                    "delta_orig": dw_orig,
                    "delta_pert": dw_pert,
                    "delta_diff": dw_diff,
                    "abs_delta_diff": abs(dw_diff),
                }
                win_triples.append(wrec)
                win_by_lang[lang].append(wrec)
                pair_recs.append(wrec)
                win_by_w[wi].append(abs(dw_diff))
            win_by_pair[(lang, seed)] = pair_recs

    def summarize_pairs(records: Sequence[Mapping[str, object]]) -> Dict[str, object]:
        abs_vals = [float(r["abs_delta_diff"]) for r in records]
        best = max(records, key=lambda r: float(r["abs_delta_diff"]))
        return {
            "n_pairs": len(records),
            "max_abs_delta": float(best["abs_delta_diff"]),
            "median_abs_delta": float(statistics.median(abs_vals)),
            "argmax": {
                "lang": best["lang"],
                "seed": int(best["seed"]),
                "delta_orig": float(best["delta_orig"]),
                "delta_pert": float(best["delta_pert"]),
                "delta_diff": float(best["delta_diff"]),
            },
        }

    def summarize_win_records(records: Sequence[Mapping[str, object]]) -> Dict[str, object]:
        # Explicitly compute median of |Delta|, NOT |median(Delta)|.
        abs_vals = [float(r["abs_delta_diff"]) for r in records]
        best = max(records, key=lambda r: float(r["abs_delta_diff"]))
        return {
            "n_triples": len(records),
            "median_abs_delta": float(statistics.median(abs_vals)),
            "max_abs_delta": float(best["abs_delta_diff"]),
            "argmax": {
                "lang": best["lang"],
                "seed": int(best["seed"]),
                "window": int(best["window"]),
                "delta_orig": float(best["delta_orig"]),
                "delta_pert": float(best["delta_pert"]),
                "delta_diff": float(best["delta_diff"]),
            },
        }

    per_window_max_32 = [float(max(win_by_w[w])) for w in all_w]
    sum_summary = summarize_pairs(sum_pairs)
    w0_summary = summarize_pairs(w0_pairs)

    if per_window_max_32[0] != w0_summary["max_abs_delta"]:
        raise AssertionError(
            f"per_window_max_32[0]={per_window_max_32[0]} != window_0.max_abs_delta={w0_summary['max_abs_delta']}"
        )

    csv_rows: List[Dict[str, object]] = []
    sum_lookup = {(str(r["lang"]), int(r["seed"])): r for r in sum_pairs}
    w0_lookup = {(str(r["lang"]), int(r["seed"])): r for r in w0_pairs}
    for lang in langs:
        for seed in seeds:
            sr = sum_lookup[(lang, seed)]
            wr0 = w0_lookup[(lang, seed)]
            precs = win_by_pair[(lang, seed)]
            w_abs = [float(r["abs_delta_diff"]) for r in precs]
            w_best = max(precs, key=lambda r: float(r["abs_delta_diff"]))
            csv_rows.append(
                {
                    "lang": lang,
                    "seed": seed,
                    "sum32_delta_orig": float(sr["delta_orig"]),
                    "sum32_delta_pert": float(sr["delta_pert"]),
                    "sum32_delta_diff": float(sr["delta_diff"]),
                    "sum32_abs_delta_diff": float(sr["abs_delta_diff"]),
                    "w0_delta_orig": float(wr0["delta_orig"]),
                    "w0_delta_pert": float(wr0["delta_pert"]),
                    "w0_delta_diff": float(wr0["delta_diff"]),
                    "w0_abs_delta_diff": float(wr0["abs_delta_diff"]),
                    "win_median_abs_delta": float(statistics.median(w_abs)),
                    "win_max_abs_delta": float(w_best["abs_delta_diff"]),
                    "win_max_window": int(w_best["window"]),
                }
            )

    return {
        "invariance_max_abs_diff_sum": max_n_invariance_sum,
        "invariance_max_abs_diff_win": max_n_invariance_win,
        "sum_32w": {
            **sum_summary,
            "per_language": {
                lang: summarize_pairs(sum_by_lang[lang]) for lang in langs
            },
            "all_pairs": sum_pairs,
        },
        "window_0": {
            **w0_summary,
            "per_language": {
                lang: summarize_pairs(w0_by_lang[lang]) for lang in langs
            },
            "all_pairs": w0_pairs,
        },
        "individual_windows": {
            "pooled_1120": summarize_win_records(win_triples),
            "per_language": {
                lang: summarize_win_records(win_by_lang[lang]) for lang in langs
            },
            "per_window_max_32": {
                "median_of_window_maxes": float(statistics.median(per_window_max_32)),
                "max_of_window_maxes": float(max(per_window_max_32)),
                "values": per_window_max_32,
            },
        },
        "csv_rows": csv_rows,
    }


def run_selftest() -> None:
    # 1. Explicit test that median(|Delta|) != |median(Delta)|.
    signed = [-0.2, -0.1, 0.1, 0.2]
    assert abs(statistics.median(signed)) == 0.0
    assert math.isclose(statistics.median(abs(x) for x in signed), 0.15, abs_tol=1e-15)

    # 2. Analytic 2-window, 2-seed, 2-lang synthetic dataset.
    # For orig: eng KL=100 on all windows, ukr KL=400 on all windows, deu KL=200 on all windows.
    # Token counts vary by lang and window to test n-invariance.
    syn: DataMap = {}
    n_map = {("eng", 0): 17.0, ("eng", 1): 23.0, ("ukr", 0): 31.0, ("ukr", 1): 41.0, ("deu", 0): 13.0, ("deu", 1): 29.0}
    for wi in (0, 1):
        syn[(ORIG_VARIANT, "eng", wi)] = (n_map[("eng", wi)], 100.0)
        syn[(ORIG_VARIANT, "ukr", wi)] = (n_map[("ukr", wi)], 400.0)
        syn[(ORIG_VARIANT, "deu", wi)] = (n_map[("deu", wi)], 200.0)

        # seed 0: ukr flips +/-2x (Delta = +0.5 on w0, -0.5 on w1; sum KL cancels to 800 -> Delta=0)
        syn[("step_alt_s0", "eng", wi)] = (n_map[("eng", wi)], 100.0)
        syn[("step_alt_s0", "ukr", wi)] = (n_map[("ukr", wi)], 800.0 if wi == 0 else 200.0)
        syn[("step_alt_s0", "deu", wi)] = (n_map[("deu", wi)], 200.0)

        # seed 1: eng scales by 4x on w0 (Delta = -1.0 for both langs on w0), 1x on w1
        syn[("step_alt_s1", "eng", wi)] = (n_map[("eng", wi)], 400.0 if wi == 0 else 100.0)
        syn[("step_alt_s1", "ukr", wi)] = (n_map[("ukr", wi)], 400.0)
        syn[("step_alt_s1", "deu", wi)] = (n_map[("deu", wi)], 200.0)

    # Hand-derived values:
    # s0, ukr: w0 Delta=+0.5, w1 Delta=-0.5; sum32 KL=1000/200 -> ratio 1.25x -> 0.5*log2(1.25)
    # s0, deu: w0 Delta=0, w1 Delta=0; sum32 Delta=0
    # s1, ukr: w0 Delta=-1.0, w1 Delta=0; sum32 eng KL=500/200=2.5x -> -0.5*log2(2.5)
    # s1, deu: w0 Delta=-1.0, w1 Delta=0; sum32 -> -0.5*log2(2.5)
    # Sorted |Delta_w| (8 values): [0, 0, 0, 0, 0.5, 0.5, 1.0, 1.0] -> median = 0.25, max = 1.0.
    # Notice signed Delta_w median would be 0.0, whereas median(|Delta_w|) = 0.25!
    res = analyze_dataset(syn, langs=("ukr", "deu"), seeds=(0, 1), n_windows=2)
    expected_s1_sum = 0.5 * math.log2(2.5)
    expected_s0_ukr_sum = 0.5 * math.log2(1.25)
    assert math.isclose(res["sum_32w"]["max_abs_delta"], expected_s1_sum, abs_tol=1e-15)
    assert math.isclose(
        res["sum_32w"]["per_language"]["ukr"]["max_abs_delta"],
        max(expected_s0_ukr_sum, expected_s1_sum),
        abs_tol=1e-15,
    )
    assert math.isclose(res["window_0"]["max_abs_delta"], 1.0, abs_tol=1e-15)
    assert math.isclose(res["individual_windows"]["pooled_1120"]["median_abs_delta"], 0.25, abs_tol=1e-15)
    assert math.isclose(res["individual_windows"]["pooled_1120"]["max_abs_delta"], 1.0, abs_tol=1e-15)
    assert math.isclose(res["individual_windows"]["per_window_max_32"]["median_of_window_maxes"], 0.75, abs_tol=1e-15)
    assert res["invariance_max_abs_diff_sum"] < 1e-14
    assert res["invariance_max_abs_diff_win"] < 1e-14

    # 3. Verify scaling all token counts n by arbitrary positive factors leaves Delta unchanged.
    syn_scaled: DataMap = {
        (v, l, w): (nv * (7.0 if l == "eng" else 19.0) * (w + 1), kv)
        for (v, l, w), (nv, kv) in syn.items()
    }
    res_scaled = analyze_dataset(syn_scaled, langs=("ukr", "deu"), seeds=(0, 1), n_windows=2)
    assert math.isclose(
        res_scaled["sum_32w"]["max_abs_delta"],
        res["sum_32w"]["max_abs_delta"],
        abs_tol=1e-14,
    )
    assert math.isclose(
        res_scaled["individual_windows"]["pooled_1120"]["median_abs_delta"],
        res["individual_windows"]["pooled_1120"]["median_abs_delta"],
        abs_tol=1e-14,
    )

    # 4. Real data SHA-256, grid integrity, and n-invariance checks.
    for model, _, _ in MODELS:
        data, sha, _ = verify_and_load_csv(DIR / model, model)
        real_res = analyze_dataset(data)
        assert real_res["invariance_max_abs_diff_sum"] < 1e-13
        assert real_res["invariance_max_abs_diff_win"] < 1e-13
        print(
            f"SELFTEST_DATA_OK {model}: sha256={sha[:12]}... "
            f"inv_sum={real_res['invariance_max_abs_diff_sum']:.2e} "
            f"inv_win={real_res['invariance_max_abs_diff_win']:.2e}"
        )

    print("SELFTEST: PASS")


def fmt(x: float) -> str:
    return f"{x:.6f}"


def build_report(payload: Mapping[str, object]) -> str:
    lines: List[str] = [
        "# Blind Independent 32-Window ULP Perturbation Recount (Qra-1b & OLMo-2-1B)",
        "",
        "Descriptive recount only — **no threshold and no verdict**.",
        "",
        "## Method",
        "- Implementation: pure Python standard library (`recount_ulp32_cpu.py`), zero imports from `ds`, `core`, or `scripts/bits_*`.",
        "- Blindness: performed without reading `PLAN.md` entries after `2026-12-31 19:45` or `results/2026-12-22_support/ulp_32w_cpu/`.",
        "- Corpus / scheme: `ntrex`, `u16`, windows `0..31`, variants `orig` and `step_alt_s0..s4`, reference language `eng`, target languages `ukr, deu, pol, ces, bul, tur, ell` (`7 × 5 = 35` `(lang, seed)` pairs; `7 × 5 × 32 = 1120` `(lang, seed, window)` triples per model).",
        "- Formulas:",
        "  - `KL(lang, v) = sum(kl_sum) / sum(n)` (identical for `Delta` to raw `kl_sum` because `N_eng / N_lang` cancels; numerically checked `< 1e-13`).",
        "  - `delta(lang, v) = 0.5 * log2(KL(lang, v) / KL(eng, v))`.",
        "  - `Delta = delta(perturbed) - delta(orig)`.",
        "  - Individual-window median is explicitly `median(|Delta|)`, not `|median(Delta)|`.",
        "",
        "## Input Checksums",
    ]
    models_dict = payload["models"]
    assert isinstance(models_dict, dict)
    for model, mdata in models_dict.items():
        lines.append(
            f"- `{model}` (`{mdata['repo']}`, commit `{mdata['source_commit']}`): "
            f"`{mdata['csv_path']}` sha256=`{mdata['csv_sha256']}` "
            f"(inv_sum=`{mdata['invariance_max_abs_diff_sum']:.2e}`, inv_win=`{mdata['invariance_max_abs_diff_win']:.2e}`)"
        )

    lines.extend([
        "",
        "## Headline Summary (bits)",
        "",
        "| Model | `sum_32w` max `|Delta|` (argmax) | `window_0` max `|Delta|` (argmax) | 1120 windows median `|Delta|` | 1120 windows max `|Delta|` (argmax) | 32 window-maxes median |",
        "|---|---|---|---|---|---|",
    ])
    for model, mdata in models_dict.items():
        s = mdata["sum_32w"]
        w0 = mdata["window_0"]
        iw = mdata["individual_windows"]["pooled_1120"]
        wm = mdata["individual_windows"]["per_window_max_32"]
        sa = s["argmax"]
        w0a = w0["argmax"]
        iwa = iw["argmax"]
        lines.append(
            f"| `{model}` "
            f"| {s['max_abs_delta']:.6f} (`{sa['lang']}`, s{sa['seed']}, Δ={sa['delta_diff']:+.6f}) "
            f"| {w0['max_abs_delta']:.6f} (`{w0a['lang']}`, s{w0a['seed']}, Δ={w0a['delta_diff']:+.6f}) "
            f"| {iw['median_abs_delta']:.6f} "
            f"| {iw['max_abs_delta']:.6f} (`{iwa['lang']}`, s{iwa['seed']}, w{iwa['window']}, Δ={iwa['delta_diff']:+.6f}) "
            f"| {wm['median_of_window_maxes']:.6f} |"
        )

    for model, mdata in models_dict.items():
        lines.extend([
            "",
            f"## Per-Language Breakdown: `{model}`",
            "",
            "| Lang | `sum_32w` max `|Delta|` (seed) | `window_0` max `|Delta|` (seed) | 160 windows median `|Delta|` | 160 windows max `|Delta|` (seed, window) |",
            "|---|---|---|---|---|",
        ])
        for lang in NON_ENG_LANGS:
            sl = mdata["sum_32w"]["per_language"][lang]
            w0l = mdata["window_0"]["per_language"][lang]
            iwl = mdata["individual_windows"]["per_language"][lang]
            lines.append(
                f"| `{lang}` "
                f"| {sl['max_abs_delta']:.6f} (s{sl['argmax']['seed']}, Δ={sl['argmax']['delta_diff']:+.6f}) "
                f"| {w0l['max_abs_delta']:.6f} (s{w0l['argmax']['seed']}, Δ={w0l['argmax']['delta_diff']:+.6f}) "
                f"| {iwl['median_abs_delta']:.6f} "
                f"| {iwl['max_abs_delta']:.6f} (s{iwl['argmax']['seed']}, w{iwl['argmax']['window']}, Δ={iwl['argmax']['delta_diff']:+.6f}) |"
            )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true", help="Run analytic and integrity self-tests.")
    args = parser.parse_args()

    if args.selftest:
        run_selftest()
        return

    models_out: Dict[str, object] = {}
    all_csv_rows: List[Dict[str, object]] = []

    for model, src_commit, repo in MODELS:
        data, csv_sha, rel_csv = verify_and_load_csv(DIR / model, model)
        res = analyze_dataset(data)
        assert res["invariance_max_abs_diff_sum"] < 1e-13
        assert res["invariance_max_abs_diff_win"] < 1e-13
        csv_rows = res.pop("csv_rows")
        assert isinstance(csv_rows, list)
        for r in csv_rows:
            all_csv_rows.append({"model": model, **r})
        models_out[model] = {
            "repo": repo,
            "source_commit": src_commit,
            "csv_path": f"{model}/{rel_csv}",
            "csv_sha256": csv_sha,
            **res,
        }

    payload = {
        "description": "Blind independent 32-window ULP perturbation recount for Qra-1b and OLMo-2-1B",
        "no_threshold_no_verdict": True,
        "corpus": CORPUS,
        "scheme": SCHEME,
        "ref_lang": REF_LANG,
        "non_eng_langs": list(NON_ENG_LANGS),
        "seeds": list(SEEDS),
        "n_windows": N_WINDOWS,
        "models": models_out,
    }

    json_path = DIR / "recount_ulp32_cpu.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    csv_path = DIR / "recount_ulp32_cpu.csv"
    fieldnames = [
        "model",
        "lang",
        "seed",
        "sum32_delta_orig",
        "sum32_delta_pert",
        "sum32_delta_diff",
        "sum32_abs_delta_diff",
        "w0_delta_orig",
        "w0_delta_pert",
        "w0_delta_diff",
        "w0_abs_delta_diff",
        "win_median_abs_delta",
        "win_max_abs_delta",
        "win_max_window",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_csv_rows:
            writer.writerow(r)

    report_path = DIR / "RECOUNT_REPORT.md"
    report_path.write_text(build_report(payload), encoding="utf-8")

    for model, mdata in models_out.items():
        s = mdata["sum_32w"]
        w0 = mdata["window_0"]
        iw = mdata["individual_windows"]["pooled_1120"]
        wm = mdata["individual_windows"]["per_window_max_32"]
        print(
            f"{model}: "
            f"sum32_max={s['max_abs_delta']:.9f} ({s['argmax']['lang']}, s{s['argmax']['seed']}, d={s['argmax']['delta_diff']:+.9f}) | "
            f"w0_max={w0['max_abs_delta']:.9f} ({w0['argmax']['lang']}, s{w0['argmax']['seed']}, d={w0['argmax']['delta_diff']:+.9f}) | "
            f"win1120_med={iw['median_abs_delta']:.9f} win1120_max={iw['max_abs_delta']:.9f} "
            f"({iw['argmax']['lang']}, s{iw['argmax']['seed']}, w{iw['argmax']['window']}, d={iw['argmax']['delta_diff']:+.9f}) | "
            f"wmax32_med={wm['median_of_window_maxes']:.9f}"
        )


if __name__ == "__main__":
    main()
