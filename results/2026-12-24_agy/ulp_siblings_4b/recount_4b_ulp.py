#!/usr/bin/env python3
"""Blind independent recount of 4B siblings 6-level ULP perturbation.

Uses only the Python standard library and numpy (zero imports from ds code,
scripts/bits_support.py, scripts/bits_analyze.py, or scripts/bits_measure.py).

Usage:
    python3 recount_4b_ulp.py --selftest
    python3 recount_4b_ulp.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import pathlib
import subprocess
from typing import Dict, List, Tuple

import numpy as np

DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = DIR.parents[2]
OLD_DATA_COMMIT = "6035bef882cb65415ef340d524d39c7f9be34627"

MODELS = ("mamaylm-4b", "bggpt-4b")
CORPORA = ("ntrex", "wmt24pp")
LANGS = ("eng", "ukr", "bul")
LEVELS = (8, 11, 16, 23, 32, 64)
SCHEMES = tuple(f"u{L}" for L in LEVELS)
BITS = np.log2(np.asarray(LEVELS, dtype=np.float64))
VARIANTS = ("orig", "step_alt_s0", "step_alt_s1", "step_alt_s2", "step_alt_s3", "step_alt_s4")
N_WINDOWS = 32
B_DRAWS = 10000
SEED = 20261231


def parse_sha256sums(path: pathlib.Path) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, rel = line.split(None, 1)
        out[rel.strip()] = digest.strip()
    return out


def verify_and_load_csv(rel_path: str, expected_sha: str, model: str, corpus: str) -> Dict[Tuple[str, str, str, int], Tuple[float, float]]:
    p = DIR / rel_path
    raw = p.read_bytes()
    got_sha = hashlib.sha256(raw).hexdigest()
    if got_sha != expected_sha:
        raise ValueError(f"SHA-256 mismatch for {rel_path}: {got_sha} != {expected_sha}")
    out: Dict[Tuple[str, str, str, int], Tuple[float, float]] = {}
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")))
    for r in reader:
        if r["model"] != model or r["corpus"] != corpus:
            raise ValueError(f"Unexpected model/corpus in {rel_path}: {r}")
        lang = r["lang"]
        sch = r["scheme"]
        var = r["variant"]
        wi = int(r["window"])
        n_val = float(r["n"])
        kl_val = float(r["kl_sum"])
        if not (math.isfinite(n_val) and math.isfinite(kl_val) and n_val > 0.0 and kl_val > 0.0):
            raise ValueError(f"Bad n/kl in {rel_path}: {r}")
        key = (var, lang, sch, wi)
        if key in out:
            raise ValueError(f"Duplicate key in {rel_path}: {key}")
        out[key] = (n_val, kl_val)

    # Confirm complete grid: 6 variants x 3 langs x 6 schemes x 32 windows = 3456 rows.
    expected_count = len(VARIANTS) * len(LANGS) * len(SCHEMES) * N_WINDOWS
    if len(out) != expected_count:
        raise ValueError(f"Incomplete grid in {rel_path}: {len(out)} != {expected_count}")
    for v in VARIANTS:
        for l in LANGS:
            for s in SCHEMES:
                for w in range(N_WINDOWS):
                    if (v, l, s, w) not in out:
                        raise ValueError(f"Missing {(v, l, s, w)} in {rel_path}")
    return out


def make_window_counts(rng: np.random.Generator, n_windows: int, b_draws: int) -> np.ndarray:
    """Shape [b_draws + 1, n_windows]; row 0 is all ones (full sample)."""
    idx = rng.integers(0, n_windows, size=(b_draws, n_windows))
    counts = np.zeros((b_draws + 1, n_windows), dtype=np.float64)
    counts[0] = 1.0
    np.add.at(counts, (np.repeat(np.arange(1, b_draws + 1), n_windows), idx.ravel()), 1.0)
    return counts


def compute_delta16_curve(
    k_eng_16: np.ndarray,
    k_lang_levels: np.ndarray,
    bits: np.ndarray = BITS,
) -> Tuple[np.ndarray, bool, bool, int]:
    """Compute delta16 = b_cross(KL_lang(b) == KL_eng(L=16)) - 4, clipped to [-1, 2].

    Args:
        k_eng_16: shape [B + 1], mean KL/token for English at L=16.
        k_lang_levels: shape [B + 1, len(bits)], mean KL/token for target language.

    Returns:
        (delta [B + 1], extrapolated_pt, clipped_pt, nan_draws)
    """
    t = np.log(k_eng_16)
    y = np.log(k_lang_levels)
    above = y > t[:, None]
    last = np.where(above.any(axis=-1), len(bits) - 1 - np.argmax(above[:, ::-1], axis=-1), -1)
    idx = np.clip(last, 0, len(bits) - 2)
    y0 = np.take_along_axis(y, idx[:, None], axis=-1)[:, 0]
    y1 = np.take_along_axis(y, idx[:, None] + 1, axis=-1)[:, 0]
    b_cross = bits[idx] + (t - y0) * (bits[idx + 1] - bits[idx]) / (y1 - y0)
    raw_delta = b_cross - 4.0
    bad = (b_cross < bits[0] - 1.0) | (b_cross > bits[-1] + 1.0)
    delta = np.where(bad, np.nan, np.clip(raw_delta, -1.0, 2.0))
    extrapolated_pt = bool((last[0] < 0) or (last[0] >= len(bits) - 1))
    clipped_pt = bool((raw_delta[0] < -1.0) or (raw_delta[0] > 2.0))
    nan_draws = int(np.isnan(delta[1:]).sum())
    return delta, extrapolated_pt, clipped_pt, nan_draws


def ci95(arr: np.ndarray) -> Dict[str, float]:
    point = float(arr[0])
    reps = arr[1:]
    finite = reps[np.isfinite(reps)]
    if len(finite) == 0:
        return {"point": point, "lo": float("nan"), "hi": float("nan"), "n_finite": 0}
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return {"point": point, "lo": float(lo), "hi": float(hi), "n_finite": int(len(finite))}


def sibling_contrast(
    d_mamay_ukr: np.ndarray,
    d_bggpt_ukr: np.ndarray,
    d_mamay_bul: np.ndarray,
    d_bggpt_bul: np.ndarray,
) -> Dict[str, object]:
    """Positive = adapted model needs fewer bits on its adapted language."""
    eff_ukr = d_bggpt_ukr - d_mamay_ukr
    eff_bul = d_mamay_bul - d_bggpt_bul
    eff_mean = 0.5 * (eff_ukr + eff_bul)
    cu, cb, cm = ci95(eff_ukr), ci95(eff_bul), ci95(eff_mean)
    all_lo_gt_0 = bool(cu["lo"] > 0.0 and cb["lo"] > 0.0 and cm["lo"] > 0.0)
    return {
        "ukr": cu,
        "bul": cb,
        "mean": cm,
        "all_lo_gt_0": all_lo_gt_0,
    }


def extract_vec(data: Dict[Tuple[str, str, str, int], Tuple[float, float]], var: str, lang: str, sch: str) -> Tuple[np.ndarray, np.ndarray]:
    n_vec = np.array([data[(var, lang, sch, w)][0] for w in range(N_WINDOWS)], dtype=np.float64)
    kl_vec = np.array([data[(var, lang, sch, w)][1] for w in range(N_WINDOWS)], dtype=np.float64)
    return n_vec, kl_vec


def load_old_windows_from_git(model: str, corpus: str) -> Dict[Tuple[str, str, str, int], Tuple[float, float]]:
    """Read pre-6035bef8 old windows.csv solely for --selftest formula verification."""
    rel = f"results/2026-12-22_support/data/{model}.legacy32/windows.csv"
    raw = subprocess.check_output(["git", "-C", str(REPO_ROOT), "show", f"{OLD_DATA_COMMIT}:{rel}"], text=True)
    out: Dict[Tuple[str, str, str, int], Tuple[float, float]] = {}
    for r in csv.DictReader(io.StringIO(raw)):
        if r["variant"] != "a" or r["partner"] != "" or r["corpus"] != corpus:
            continue
        if r["lang"] not in LANGS or r["scheme"] not in SCHEMES:
            continue
        out[("orig", r["lang"], r["scheme"], int(r["window"]))] = (float(r["n"]), float(r["kl"]))
    return out


def run_selftest() -> None:
    # 1. Exact power-law test: KL(L) = c * L^(-2) => log KL = log c - 2 * b.
    # For slope -2, b_cross - 4 = 0.5 * log2(c_lang / c_eng).
    ones = np.ones((1, 4), dtype=np.float64)
    c_eng = 1.0
    k_eng_16 = np.array([c_eng * (16.0 ** -2)], dtype=np.float64)
    # 4x larger KL at same L => +1.0 bit
    c_lang = 4.0
    k_lang_lv = np.array([[c_lang * (L ** -2) for L in LEVELS]], dtype=np.float64)
    d16, ext, clip, nans = compute_delta16_curve(k_eng_16, k_lang_lv)
    assert math.isclose(float(d16[0]), 1.0, abs_tol=1e-12), d16
    assert (ext is False) and (clip is False) and (nans == 0)
    r_delta = 0.5 * math.log2(float(k_lang_lv[0, LEVELS.index(16)]) / float(k_eng_16[0]))
    assert math.isclose(r_delta, 1.0, abs_tol=1e-12)

    # 2. Sibling contrast & all_lo_gt_0 pass/fail check.
    z = np.full(101, 0.0)
    p = np.full(101, 0.5)
    m = np.full(101, -0.1)
    s_pass = sibling_contrast(z, p, p, z)
    assert s_pass["all_lo_gt_0"] is True and math.isclose(s_pass["mean"]["point"], 0.5, abs_tol=1e-12)
    s_fail = sibling_contrast(z, p, m, z)
    assert s_fail["all_lo_gt_0"] is False and math.isclose(s_fail["mean"]["point"], 0.2, abs_tol=1e-12)

    # 3. Extrapolation & clipping flags (KL_lang = 64x KL_eng => raw_delta = +3.0 -> clipped to 2.0, ext=True).
    k_ext = np.array([[64.0 * (L ** -2) for L in LEVELS]], dtype=np.float64)
    d_ext, ext_f, clip_f, _ = compute_delta16_curve(k_eng_16, k_ext)
    assert math.isclose(float(d_ext[0]), 2.0, abs_tol=1e-12)
    assert ext_f is True and clip_f is True
    # Beyond BITS[-1] + 1 (= 7) => NaN (KL_lang = 256x KL_eng => raw_delta = +4.0, b_cross = 8.0)
    k_bad = np.array([[256.0 * (L ** -2) for L in LEVELS]], dtype=np.float64)
    d_bad, ext_b, _, _ = compute_delta16_curve(k_eng_16, k_bad)
    assert np.isnan(d_bad[0]) and ext_b is True

    # 4. Pre-6035bef8 old data sanity check (NOT touching 01c01732!).
    c_one = np.ones((1, N_WINDOWS), dtype=np.float64)
    for corpus, expected_pt, tol in (("ntrex", 0.24537611132109016, 1e-12), ("wmt24pp", 0.240, 1e-3)):
        old_d = {m: load_old_windows_from_git(m, corpus) for m in MODELS}
        ds = {}
        for m_name in MODELS:
            n_e, kl_e = extract_vec(old_d[m_name], "orig", "eng", "u16")
            k_e16 = (c_one @ kl_e) / (c_one @ n_e)
            for l in ("ukr", "bul"):
                ks = []
                for s in SCHEMES:
                    n_l, kl_l = extract_vec(old_d[m_name], "orig", l, s)
                    ks.append((c_one @ kl_l) / (c_one @ n_l))
                k_lv = np.stack(ks, axis=-1)
                ds[(m_name, l)], _, _, _ = compute_delta16_curve(k_e16, k_lv)
        sib = sibling_contrast(ds[("mamaylm-4b", "ukr")], ds[("bggpt-4b", "ukr")],
                               ds[("mamaylm-4b", "bul")], ds[("bggpt-4b", "bul")])
        pt = sib["mean"]["point"]
        assert abs(pt - expected_pt) < tol, f"old {corpus} mismatch: {pt} vs {expected_pt}"
        print(f"OLD SANITY CHECK {corpus}: mean={pt:.12f} (expected {expected_pt:.12f}, diff={abs(pt - expected_pt):.2e})")

    print("SELFTEST: PASS")


def write_csv(path: pathlib.Path, rows: List[Dict[str, object]]) -> None:
    fields = [
        "corpus", "measure", "variant",
        "ukr_point", "ukr_lo", "ukr_hi",
        "bul_point", "bul_lo", "bul_hi",
        "mean_point", "mean_lo", "mean_hi",
        "all_lo_gt_0", "any_extrapolated", "any_clipped",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
        return

    sha_map = parse_sha256sums(DIR / "sha256sums.txt")
    rng = np.random.default_rng(SEED)

    payload: Dict[str, object] = {
        "schema": 1,
        "independence": "Pure Python stdlib + numpy; zero imports from ds code or scripts/bits_support.py",
        "bootstrap": {
            "B": B_DRAWS,
            "seed": SEED,
            "unit": "32 shared windows per corpus",
            "ci": "95% percentile [2.5, 97.5]",
        },
        "sources_sha256": {},
        "corpora": {},
    }
    csv_rows: List[Dict[str, object]] = []

    for corpus in CORPORA:
        data_by_model: Dict[str, Dict[Tuple[str, str, str, int], Tuple[float, float]]] = {}
        for m in MODELS:
            rel = f"raw/ulp_windows/{m}/{corpus}/windows_ulp.csv"
            data_by_model[m] = verify_and_load_csv(rel, sha_map[rel], m, corpus)
            payload["sources_sha256"][rel] = sha_map[rel]

        counts = make_window_counts(rng, N_WINDOWS, B_DRAWS)
        delta16_out: Dict[str, object] = {}
        ratio_out: Dict[str, object] = {}
        extrap_flags: Dict[str, Dict[str, Dict[str, bool]]] = {}
        clip_flags: Dict[str, Dict[str, Dict[str, bool]]] = {}
        nan_counts: Dict[str, Dict[str, Dict[str, int]]] = {}

        for v in VARIANTS:
            d16_vals: Dict[Tuple[str, str], np.ndarray] = {}
            r16_vals: Dict[Tuple[str, str], np.ndarray] = {}
            extrap_flags[v] = {}
            clip_flags[v] = {}
            nan_counts[v] = {}

            for m in MODELS:
                n_e, kl_e = extract_vec(data_by_model[m], v, "eng", "u16")
                k_e16 = (counts @ kl_e) / (counts @ n_e)
                extrap_flags[v][m] = {}
                clip_flags[v][m] = {}
                nan_counts[v][m] = {}
                for l in ("ukr", "bul"):
                    ks = []
                    for s in SCHEMES:
                        n_l, kl_l = extract_vec(data_by_model[m], v, l, s)
                        ks.append((counts @ kl_l) / (counts @ n_l))
                    k_lv = np.stack(ks, axis=-1)
                    d_arr, ext_pt, clip_pt, n_nan = compute_delta16_curve(k_e16, k_lv)
                    d16_vals[(m, l)] = d_arr
                    extrap_flags[v][m][l] = ext_pt
                    clip_flags[v][m][l] = clip_pt
                    nan_counts[v][m][l] = n_nan
                    k_l16 = ks[LEVELS.index(16)]
                    r16_vals[(m, l)] = 0.5 * np.log2(k_l16 / k_e16)

            d_sib = sibling_contrast(
                d16_vals[("mamaylm-4b", "ukr")], d16_vals[("bggpt-4b", "ukr")],
                d16_vals[("mamaylm-4b", "bul")], d16_vals[("bggpt-4b", "bul")],
            )
            any_ext = any(extrap_flags[v][m][l] for m in MODELS for l in ("ukr", "bul"))
            any_clip = any(clip_flags[v][m][l] for m in MODELS for l in ("ukr", "bul"))
            any_nan = sum(nan_counts[v][m][l] for m in MODELS for l in ("ukr", "bul"))
            d_sib["extrapolated"] = extrap_flags[v]
            d_sib["clipped"] = clip_flags[v]
            d_sib["nan_draws"] = nan_counts[v]
            d_sib["any_extrapolated"] = any_ext
            d_sib["any_clipped"] = any_clip
            d_sib["total_nan_draws"] = any_nan
            delta16_out[v] = d_sib

            r_sib = sibling_contrast(
                r16_vals[("mamaylm-4b", "ukr")], r16_vals[("bggpt-4b", "ukr")],
                r16_vals[("mamaylm-4b", "bul")], r16_vals[("bggpt-4b", "bul")],
            )
            ratio_out[v] = r_sib

            csv_rows.append({
                "corpus": corpus, "measure": "delta16", "variant": v,
                "ukr_point": f"{d_sib['ukr']['point']:.9f}",
                "ukr_lo": f"{d_sib['ukr']['lo']:.9f}",
                "ukr_hi": f"{d_sib['ukr']['hi']:.9f}",
                "bul_point": f"{d_sib['bul']['point']:.9f}",
                "bul_lo": f"{d_sib['bul']['lo']:.9f}",
                "bul_hi": f"{d_sib['bul']['hi']:.9f}",
                "mean_point": f"{d_sib['mean']['point']:.9f}",
                "mean_lo": f"{d_sib['mean']['lo']:.9f}",
                "mean_hi": f"{d_sib['mean']['hi']:.9f}",
                "all_lo_gt_0": d_sib["all_lo_gt_0"],
                "any_extrapolated": any_ext,
                "any_clipped": any_clip,
            })
            csv_rows.append({
                "corpus": corpus, "measure": "ratio_u16", "variant": v,
                "ukr_point": f"{r_sib['ukr']['point']:.9f}",
                "ukr_lo": f"{r_sib['ukr']['lo']:.9f}",
                "ukr_hi": f"{r_sib['ukr']['hi']:.9f}",
                "bul_point": f"{r_sib['bul']['point']:.9f}",
                "bul_lo": f"{r_sib['bul']['lo']:.9f}",
                "bul_hi": f"{r_sib['bul']['hi']:.9f}",
                "mean_point": f"{r_sib['mean']['point']:.9f}",
                "mean_lo": f"{r_sib['mean']['lo']:.9f}",
                "mean_hi": f"{r_sib['mean']['hi']:.9f}",
                "all_lo_gt_0": "",
                "any_extrapolated": "",
                "any_clipped": "",
            })

        def spans(measure_dict):
            res = {}
            for k in ("ukr", "bul", "mean"):
                pts = [measure_dict[v][k]["point"] for v in VARIANTS]
                los = [measure_dict[v][k]["lo"] for v in VARIANTS]
                his = [measure_dict[v][k]["hi"] for v in VARIANTS]
                res[k] = {
                    "point_min": float(min(pts)), "point_max": float(max(pts)),
                    "lo_min": float(min(los)), "lo_max": float(max(los)),
                    "hi_min": float(min(his)), "hi_max": float(max(his)),
                    "point_span": float(max(pts) - min(pts)),
                }
            return res

        payload["corpora"][corpus] = {
            "delta16": delta16_out,
            "delta16_spans": spans(delta16_out),
            "all_6_variants_lo_gt_0": bool(all(delta16_out[v]["all_lo_gt_0"] for v in VARIANTS)),
            "any_extrapolated_any_variant": bool(any(delta16_out[v]["any_extrapolated"] for v in VARIANTS)),
            "any_clipped_any_variant": bool(any(delta16_out[v]["any_clipped"] for v in VARIANTS)),
            "total_nan_draws_all_variants": int(sum(delta16_out[v]["total_nan_draws"] for v in VARIANTS)),
            "ratio_u16": ratio_out,
            "ratio_u16_spans": spans(ratio_out),
        }

    write_csv(DIR / "recount_4b_ulp.csv", csv_rows)
    (DIR / "recount_4b_ulp.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(f"DONE: wrote recount_4b_ulp.csv ({len(csv_rows)} rows) and recount_4b_ulp.json")


if __name__ == "__main__":
    main()
