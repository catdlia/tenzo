#!/usr/bin/env python3
"""Independent delta analyzer for the bits study (claude/2026-12-22-bits), written from RESULTS/PLAN.md only.

This file deliberately does not import or read any code from the bits branch.  It implements the metric
of results/2026-12-22_bits/PLAN.md section 4:

  points (x, y) = (log2 L, ln KL(L)); linear interpolation between grid nodes;
  target y = ln KL_EN(L_t), L_t in {4, 8, 16};
  b_lang = the last (largest b) downward crossing of target by the language curve;
  target outside the curve range uses the extreme segment and is marked extrapolated;
  extrapolation more than 1 bit outside the grid range -> NaN / model out of pool;
  delta = b_lang - b_EN.

It also contains independent synthetic tests on curves with known delta and small helpers for B1-B3
verdict thresholds.  When bits data exist, an adapter will feed the window curves here; no bits code is read.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

GRID_L = [3, 4, 5, 6, 8, 11, 16, 23, 32, 64, 256]
TARGET_L = [4, 8, 16]


def curve_pairs(curve):
    """Curve as sorted [(L, KL)] with positive finite KL."""
    items = []
    if isinstance(curve, dict):
        items = [(float(k), float(v)) for k, v in curve.items()]
    else:
        items = [(float(x), float(y)) for x, y in curve]
    items = [(L, kl) for L, kl in items if math.isfinite(L) and math.isfinite(kl) and L > 0 and kl > 0]
    items.sort(key=lambda t: t[0])
    if len(items) < 2:
        raise ValueError("curve needs at least two positive finite points")
    return items


def _xy(body):
    pts = curve_pairs(body)
    xs = [math.log2(L) for L, _ in pts]
    ys = [math.log(kl) for _, kl in pts]
    return pts, xs, ys


def crossing_b(curve, target_kl):
    """Last (largest b) downward crossing of KL=target_kl on the log2(L)-log(KL) linear curve.

    Returns dict: b, extrapolated (bool), extrapolated_depth (bits beyond grid), valid, why.
    Downward crossing: y(left) >= log(target) >= y(right) on a segment with y(left) >= y(right).
    If target is outside the curve's y range, extend the extreme segment (leftmost for too-high
    target, rightmost for too-low target) and flag extrapolated.  A crossing farther than 1 bit
    beyond the grid edge is invalid (NaN), per PLAN section 3.
    """
    if not (target_kl > 0 and math.isfinite(target_kl)):
        return {"b": None, "extrapolated": False, "extrapolated_depth": None, "valid": False, "why": "bad_target"}
    pts, xs, ys = _xy(curve)
    ty = math.log(target_kl)
    eps = 1e-15
    # downward crossings, largest x chosen
    cands = []
    for i in range(len(pts) - 1):
        x0, x1 = xs[i], xs[i + 1]
        y0, y1 = ys[i], ys[i + 1]
        if y0 + eps >= ty >= y1 - eps and y0 >= y1:
            if abs(y1 - y0) < 1e-18:
                continue
            frac = (ty - y0) / (y1 - y0)
            cands.append((x0 + frac * (x1 - x0), False))
    extrapolated = False
    if cands:
        b = max(cands)[0]
    else:
        ymin, ymax = min(ys), max(ys)
        if ty > ymax + eps:
            i, extrapolated = 0, True
        elif ty < ymin - eps:
            i, extrapolated = len(pts) - 2, True
        else:
            # target inside range but no downward crossing (noisy/non-monotone curve): pick any
            # bracketing segment closest to the right edge; mark it as noisy.
            brack = []
            for j in range(len(pts) - 1):
                y0, y1 = ys[j], ys[j + 1]
                if min(y0, y1) - eps <= ty <= max(y0, y1) + eps and abs(y1 - y0) >= 1e-18:
                    frac = (ty - y0) / (y1 - y0)
                    brack.append(xs[j] + frac * (xs[j + 1] - xs[j]))
            if not brack:
                return {"b": None, "extrapolated": False, "extrapolated_depth": None, "valid": False, "why": "no_crossing"}
            return {"b": max(brack), "extrapolated": False, "extrapolated_depth": 0.0, "valid": True,
                    "why": "non_monotone_fallback"}
        x0, x1 = xs[i], xs[i + 1]
        y0, y1 = ys[i], ys[i + 1]
        if abs(y1 - y0) < 1e-18:
            return {"b": None, "extrapolated": True, "extrapolated_depth": None, "valid": False, "why": "flat_extreme"}
        frac = (ty - y0) / (y1 - y0)
        b = x0 + frac * (x1 - x0)
    lo_edge, hi_edge = xs[0], xs[-1]
    depth = 0.0
    if b < lo_edge:
        depth = lo_edge - b
    elif b > hi_edge:
        depth = b - hi_edge
    if depth > 1.0 + 1e-12:
        return {"b": None, "extrapolated": True, "extrapolated_depth": depth, "valid": False,
                "why": "extrapolated_more_than_1_bit"}
    return {"b": b, "extrapolated": bool(extrapolated), "extrapolated_depth": depth, "valid": True, "why": "ok"}


def kl_at(curve, L):
    """ln-interpolated KL at L on the (log2 L, ln KL) line; exact at nodes."""
    pts, xs, ys = _xy(curve)
    x = math.log2(float(L))
    for (Li, _), xi in zip(pts, xs):
        if math.isclose(float(Li), float(L), rel_tol=1e-12, abs_tol=1e-12):
            return float(dict(pts)[Li])
    if x < xs[0] or x > xs[-1]:
        raise ValueError(f"L={L} outside curve range [{pts[0][0]}, {pts[-1][0]}]")
    for i in range(len(pts) - 1):
        if xs[i] <= x <= xs[i + 1]:
            frac = (x - xs[i]) / (xs[i + 1] - xs[i])
            ly = ys[i] + frac * (ys[i + 1] - ys[i])
            return math.exp(ly)
    raise ValueError("unreachable")


def l_star_for(delta):
    """B3 L* = round(16 * 2^delta), clipped to [3, 256]; None for non-finite delta."""
    if delta is None or not math.isfinite(float(delta)):
        return None
    L = int(round(16.0 * (2.0 ** float(delta))))
    return max(3, min(256, L))


def delta_curves(en_curve, lang_curve, target_L=16):
    """delta = b_lang - b_EN for target KL_EN(target_L), with PLAN crossing rules (target 4, 8 or 16)."""
    if target_L not in TARGET_L:
        raise ValueError(f"target_L must be one of {TARGET_L}, got {target_L}")
    target = kl_at(en_curve, target_L)
    be = crossing_b(en_curve, target)
    bl = crossing_b(lang_curve, target)
    out = {
        "target_L": target_L, "target_kl": target,
        "b_en": be["b"], "b_lang": bl["b"],
        "en_extrapolated": be["extrapolated"], "lang_extrapolated": bl["extrapolated"],
        "en_extrapolated_depth": be["extrapolated_depth"], "lang_extrapolated_depth": bl["extrapolated_depth"],
        "en_valid": be["valid"], "lang_valid": bl["valid"],
        "en_why": be["why"], "lang_why": bl["why"],
        "extrapolated": bool(be["extrapolated"] or bl["extrapolated"]),
        "delta": None,
    }
    if be["valid"] and bl["valid"] and be["b"] is not None and bl["b"] is not None:
        out["delta"] = float(bl["b"] - be["b"])
    return out


def synthetic_curves():
    """Generate synthetic KL curves on the PLAN grid with analytically known delta."""
    tests = []

    def power_curve(shift_bits=0.0, exponent=2.0, scale=100.0):
        # KL_EN(L)=scale*L^-p; KL_lang(L)=scale*(L/2^shift)^-p.  Log-log is exactly linear,
        # so linear interpolation should recover shift exactly up to floating point.
        return {L: scale * (L ** (-exponent)) for L in GRID_L}, {
            L: scale * ((L / (2.0 ** shift_bits)) ** (-exponent)) for L in GRID_L}

    for delta in (0.0, 0.5, -0.25, 0.13):
        en, lang = power_curve(delta)
        rec = delta_curves(en, lang, 16)
        tests.append({
            "name": f"power_law_L^-2_shift_{delta}",
            "known_delta": delta, "recovered_delta": rec["delta"],
            "error": None if rec["delta"] is None else rec["delta"] - delta,
            "extrapolated": rec["extrapolated"], "valid": rec["delta"] is not None,
        })

    def shifted_grid_curve(delta, exponent=2.0, scale=100.0):
        # KL_EN(L) = scale*(L-1)^-p; KL_lang(L) = scale*(L/2^delta - 1)^-p.
        # Crossing condition is analytically L = target*2^delta, hence delta exact in the continuous
        # curve; linear interpolation on the finite log grid introduces a small finite-grid error.
        en = {L: scale * ((L - 1.0) ** (-exponent)) for L in GRID_L}
        lang = {L: scale * (((L / (2.0 ** delta)) - 1.0) ** (-exponent)) for L in GRID_L}
        return en, lang

    for delta in (0.0, 0.25, 0.5, -0.25):
        en, lang = shifted_grid_curve(delta)
        rec = delta_curves(en, lang, 16)
        tests.append({
            "name": f"grid_(L-1)^-2_shift_{delta}",
            "known_delta": delta, "recovered_delta": rec["delta"],
            "error": None if rec["delta"] is None else rec["delta"] - delta,
            "extrapolated": rec["extrapolated"], "valid": rec["delta"] is not None,
            "interpolation_shift_test": True,
        })

    # target at L=8 and L=4 too
    for t in (8, 4):
        en, lang = shifted_grid_curve(0.5)
        rec = delta_curves(en, lang, t)
        tests.append({
            "name": f"grid_(L-1)^-2_shift_0.5_target_L{t}",
            "known_delta": 0.5, "target_L": t, "recovered_delta": rec["delta"],
            "error": None if rec["delta"] is None else rec["delta"] - 0.5,
            "extrapolated": rec["extrapolated"], "valid": rec["delta"] is not None,
        })

    # extrapolation check: language curve always above target (need larger L than grid max)
    en = {L: 100.0 * L ** -2 for L in GRID_L}
    lang = {L: 400.0 * L ** -2 for L in GRID_L}  # requires L = 2*16 = 32 within grid (not extrapolated)
    # For extrapolation beyond 256: scale so target needs L=512 (one bit beyond edge -> allowed extrapolated)
    # target crossing at L=512: log2(512)-log2(16) = 5 bits.
    lang_far = {L: (512 / 16) ** 2 * 100.0 * L ** -2 for L in GRID_L}
    rec_far = delta_curves(en, lang_far, 16)
    tests.append({
        "name": "extrapolation_one_bit_beyond_grid", "known_delta": 5.0,
        "recovered_delta": rec_far["delta"],
        "error": None if rec_far["delta"] is None else rec_far["delta"] - 5.0,
        "extrapolated": rec_far["extrapolated"],
        "valid": rec_far["delta"] is not None,
    })
    # more than one bit beyond -> NaN (L=1024, 2 bits beyond the grid edge 256)
    lang_tofar = {L: (1024 / 16) ** 2 * 100.0 * L ** -2 for L in GRID_L}
    rec_tofar = delta_curves(en, lang_tofar, 16)
    tests.append({
        "name": "extrapolation_two_bits_beyond_grid_is_nan", "known_delta": 6.0,
        "recovered_delta": rec_tofar["delta"],
        "error": None, "extrapolated": rec_tofar["extrapolated"],
        "valid": rec_tofar["delta"] is not None,
        "expected_valid": False,
    })
    return tests


# ------------------------------------------------------------------------------------------------ B1-B3 helpers
def family_balanced(values_by_model):
    """Mean over families of mean over models of that family."""
    by_fam = {}
    for rec in values_by_model:
        by_fam.setdefault(rec["family"], []).append(float(rec["delta"]))
    return [sum(v) / len(v) for v in by_fam.values()], sorted(by_fam)


def b1_verdict(model_records, lo, hi):
    """B1 verdict from per-model records ({model,family,delta}) and pool CI [lo,hi].

    Order per PLAN: refutation first (hi < 0.1), then confirmation (lo > 0 and point > 0 in >=75%),
    else indeterminate.  Pool estimate is mean over families of family means.
    """
    deltas = [r["delta"] for r in model_records if r.get("delta") is not None]
    n = len(deltas)
    share_pos = (sum(1 for d in deltas if d > 0) / n) if n else None
    fam_means, fams = family_balanced([r for r in model_records if r.get("delta") is not None])
    point = (sum(fam_means) / len(fam_means)) if fam_means else None
    if hi is not None and hi < 0.1:
        verdict = "спростовано"
        note = "різниця є, але менша за 0.1 біта" if (lo is not None and lo > 0) else None
    elif lo is not None and lo > 0 and share_pos is not None and share_pos >= 0.75:
        verdict = "підтверджено"
        note = None
    else:
        verdict = "невизначено"
        note = None
    return {"verdict": verdict, "note": note, "point_family_balanced": point, "n_models": n,
            "share_models_delta_positive": share_pos, "ci": [lo, hi], "families": fams}


def b2_verdict(d8, d16, lo, hi):
    """B2: interval of delta(L=8)-delta(L=16) wholly inside [-0.25, 0.25] / outside."""
    diff = d8 - d16
    if lo is not None and hi is not None and lo >= -0.25 and hi <= 0.25:
        verdict = "підтверджено"
    elif lo is not None and hi is not None and (hi < -0.25 or lo > 0.25):
        verdict = "спростовано"
    else:
        verdict = "невизначено"
    return {"verdict": verdict, "delta8": d8, "delta16": d16, "difference": diff,
            "relative_to_delta16": (diff / d16) if d16 else None, "ci": [lo, hi]}


def b3_verdict(model_records):
    """B3: after correction point KL_UK(L*)/KL_EN(16) in [0.8,1.25] for >=2/3 models (refuted <1/3)."""
    vals = [r["ratio_corrected"] for r in model_records if r.get("ratio_corrected") is not None]
    n = len(vals)
    inside = sum(1 for v in vals if 0.8 <= v <= 1.25)
    if n == 0:
        verdict = "невизначено"
    elif 3 * inside >= 2 * n:
        verdict = "підтверджено"
    elif 3 * inside < n:
        verdict = "спростовано"
    else:
        verdict = "невизначено"
    # sensitivity: models where the uncorrected ratio is already inside [0.8,1.25]
    rest = [r for r in model_records if r.get("ratio_corrected") is not None
            and not (r.get("ratio_uncorrected") is not None and 0.8 <= r["ratio_uncorrected"] <= 1.25)]
    inside_rest = sum(1 for r in rest if 0.8 <= r["ratio_corrected"] <= 1.25)
    rest_verdict = None
    if len(rest) < 3:
        rest_verdict = "перенос майже не перевірено"
    elif 3 * inside_rest >= 2 * len(rest):
        rest_verdict = "підтверджено"
    elif 3 * inside_rest < len(rest):
        rest_verdict = "спростовано"
    else:
        rest_verdict = "невизначено"
    return {"verdict": verdict, "n_models": n, "inside": inside, "share_inside": (inside / n) if n else None,
            "without_already_inside": {"n_models": len(rest), "inside": inside_rest, "verdict": rest_verdict}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Independent delta analyzer / synthetic self-test (bits PLAN only)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.self_test:
        tests = synthetic_curves()
        ok = True
        for t in tests:
            if t.get("expected_valid") is False:
                ok = ok and (not t["valid"])
            else:
                ok = ok and t["valid"] and t["error"] is not None and abs(t["error"]) <= 0.03
        rec_b1_conf = [{"model": f"m{i}", "family": f"f{i%2}", "delta": d} for i, d in enumerate((0.5, 0.4, 0.3, 0.2))]
        rec_b1_ref = [{"model": f"m{i}", "family": f"f{i%2}", "delta": d} for i, d in enumerate((0.05, 0.06, 0.07, 0.08))]
        verdict_tests = {
            "B1_confirmed": b1_verdict(rec_b1_conf, 0.1, 0.6),
            "B1_refuted_with_note": b1_verdict(rec_b1_ref, 0.01, 0.05),
            "B1_indeterminate": b1_verdict(rec_b1_conf, -0.1, 0.6),
            "B2_confirmed": b2_verdict(0.45, 0.50, -0.1, 0.05),
            "B2_refuted": b2_verdict(0.20, 0.50, -0.6, -0.4),
            "B3_confirmed": b3_verdict([{"ratio_corrected": r, "ratio_uncorrected": r} for r in (0.9, 1.0, 1.1, 2.0)]),
            "B3_refuted": b3_verdict([{"ratio_corrected": r, "ratio_uncorrected": r} for r in (2.0, 2.0, 2.0)]),
        }
        l_star_tests = {"delta_0": l_star_for(0.0), "delta_0.5": l_star_for(0.5),
                        "delta_-0.25": l_star_for(-0.25), "delta_5_clipped": l_star_for(5.0)}
        ok_verdict = (
            verdict_tests["B1_confirmed"]["verdict"] == "підтверджено"
            and verdict_tests["B1_refuted_with_note"]["verdict"] == "спростовано"
            and verdict_tests["B1_refuted_with_note"]["note"] == "різниця є, але менша за 0.1 біта"
            and verdict_tests["B1_indeterminate"]["verdict"] == "невизначено"
            and verdict_tests["B2_confirmed"]["verdict"] == "підтверджено"
            and verdict_tests["B2_refuted"]["verdict"] == "спростовано"
            and verdict_tests["B3_confirmed"]["verdict"] == "підтверджено"
            and verdict_tests["B3_refuted"]["verdict"] == "спростовано"
            and l_star_tests == {"delta_0": 16, "delta_0.5": 23, "delta_-0.25": 13, "delta_5_clipped": 256}
        )
        res = {"purpose": "independent delta analyzer synthetic test", "tolerance_bits": 0.03,
               "passed": bool(ok and ok_verdict), "tests": tests, "verdict_helper_tests_passed": bool(ok_verdict),
               "verdict_helper_tests": verdict_tests, "l_star_tests": l_star_tests}
        text = json.dumps(res, indent=1, ensure_ascii=False)
        if a.out:
            pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(a.out).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0 if ok else 1
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
