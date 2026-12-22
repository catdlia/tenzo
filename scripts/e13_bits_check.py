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
import csv
import hashlib
import json
import math
import pathlib
import subprocess
import sys

import numpy as np

GRID_L = [3, 4, 5, 6, 8, 11, 16, 23, 32, 64, 256]
TARGET_L = [4, 8, 16]
ROOT = pathlib.Path(__file__).resolve().parents[1]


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


# ------------------------------------------------------------------------------------------------ bits data adapter
BITS_BOOT = 10000
BITS_SEED = 0
_T_CRIT_975 = {1: 12.7062, 2: 4.3027, 3: 3.1824, 4: 2.7764, 5: 2.5706, 6: 2.4470, 7: 2.3646, 8: 2.3060,
               9: 2.2622, 10: 2.2281, 11: 2.2010, 12: 2.1788, 13: 2.1604, 14: 2.1448, 15: 2.1314,
               16: 2.1199, 17: 2.1098, 18: 2.1009, 19: 2.0930, 20: 2.0860, 21: 2.0796, 22: 2.0739,
               23: 2.0687, 24: 2.0639, 25: 2.0595, 26: 2.0555, 27: 2.0518, 28: 2.0484, 29: 2.0452, 30: 2.0423}


def t_crit(df):
    if df <= 0:
        return None
    if df in _T_CRIT_975:
        return _T_CRIT_975[df]
    if df > 30:
        return 1.96 + 2.4 / df
    # linear interpolation for unusual small df not in table (none below 30, but keep safe)
    return 2.0


def _git_text(ref, path):
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{ref}:{path}"], text=True,
                                    stderr=subprocess.DEVNULL)


def _git_files(ref):
    return subprocess.check_output(["git", "-C", str(ROOT), "ls-tree", "-r", "--name-only", ref], text=True).splitlines()


def load_bits_data(ref="origin/claude/2026-12-22-bits", prefix="results/2026-12-22_bits/data"):
    files = _git_files(ref)
    dirs = sorted({f.rsplit("/", 1)[0] for f in files if f.startswith(prefix + "/") and f.endswith("/windows.csv")})
    models = {}
    for d in dirs:
        meta = json.loads(_git_text(ref, d + "/meta.json"))
        model = meta.get("model") or d.rsplit("/", 1)[-1].split(".")[0]
        if meta.get("pool", 1) != 1:
            continue
        rot_seed = meta.get("args", {}).get("rot_seed") or 0
        try:
            rot_seed = int(rot_seed)
        except (TypeError, ValueError):
            rot_seed = 0
        rows = []
        wtext = _git_text(ref, d + "/windows.csv")
        with __import__("io").StringIO(wtext) as f:
            for r in csv.DictReader(f):
                rows.append({
                    "corpus": r["corpus"], "variant": r["variant"], "lang": r["lang"],
                    "partner": r.get("partner", ""), "scheme": r["scheme"],
                    "window": int(r["window"]), "n": int(r["n"]), "kl": float(r["kl"]),
                })
        entry = models.setdefault(model, {"family": meta.get("family", "unknown"), "rots": {}, "dirs": {},
                                          "windows_sha256": {}})
        entry["rots"][rot_seed] = rows
        entry["dirs"][rot_seed] = d
        entry["windows_sha256"][rot_seed] = hashlib.sha256(wtext.encode()).hexdigest()
    return models


def _scheme_L(scheme):
    import re
    m = re.match(r"^u(\d+)$", str(scheme))
    return int(m.group(1)) if m else None


def curve_matrices(rows, corpus, variant, lang, target_lang, allowed_Ls=None):
    """Return sorted Ls, kl_w [S x W], n_w [W], nums per scheme; variant b uses partner matching.

    allowed_Ls restricts to the registered L grid (FLORES full grid; NTREX B-A2: 8,11,16,23,32) so that
    extra L* nodes measured for B3 do not silently participate in the B1/B2 delta curves.
    """
    partner = "" if variant == "a" else (target_lang if lang == "eng" else lang)
    sel = [r for r in rows if r["corpus"] == corpus and r["variant"] == variant and r["lang"] == lang
           and r["partner"] == partner and _scheme_L(r["scheme"]) is not None
           and (allowed_Ls is None or _scheme_L(r["scheme"]) in allowed_Ls)]
    by = {}
    for r in sel:
        L = _scheme_L(r["scheme"])
        w = r["window"]
        by.setdefault(L, {})[w] = (r["kl"], r["n"])
    if not by:
        return None
    win_sets = {tuple(sorted(d)) for d in by.values()}
    if len(win_sets) != 1:
        raise ValueError(f"different window ids across schemes: {corpus} {variant} {lang}")
    wins = sorted(next(iter(win_sets)))
    Ls = sorted(by)
    kl_w = np.array([[by[L][w][0] for w in wins] for L in Ls], dtype=np.float64)
    ns = [[by[L][w][1] for w in wins] for L in Ls]
    for i in range(1, len(Ls)):
        if ns[i] != ns[0]:
            raise ValueError(f"n differs across schemes for {corpus} {variant} {lang} L={Ls[i]}")
    n_w = np.array(ns[0], dtype=np.float64)
    return {"Ls": Ls, "kl_w": kl_w, "n_w": n_w, "wins": wins,
            "point": {L: float(kl_w[i].sum() / n_w.sum()) for i, L in enumerate(Ls)}}


def boot_kl_curve(cur, idx_windows):
    kl = np.take(cur["kl_w"], idx_windows, axis=1).sum(axis=2)
    nb = cur["n_w"][idx_windows].sum(axis=1)
    return kl / nb[None, :]


def crossing_b_boot(Ls, kl_boot, target_boot):
    """Vectorised last downward crossing for each bootstrap column; scalar fallback for extrapolation."""
    B = kl_boot.shape[1]
    y = np.log(kl_boot)
    ty = np.log(target_boot)
    xs = np.log2(np.asarray(Ls, dtype=float))
    b = np.full(B, np.nan)
    ext = np.zeros(B, dtype=bool)
    eps = 1e-15
    for i in range(len(Ls) - 1):
        y0, y1 = y[i], y[i + 1]
        dy = y1 - y0
        with np.errstate(divide="ignore", invalid="ignore"):
            frac = np.where(np.abs(dy) > 1e-18, (ty - y0) / dy, 0.0)
        bi = xs[i] + frac * (xs[i + 1] - xs[i])
        cond = (y0 >= ty - eps) & (y1 <= ty + eps) & (y0 >= y1) & (np.abs(dy) > 1e-18)
        b = np.where(cond, bi, b)
        ext = np.where(cond, False, ext)
    missing = np.where(np.isnan(b))[0]
    for j in missing:
        res = crossing_b(dict(zip(Ls, kl_boot[:, j])), float(target_boot[j]))
        if res["valid"] and res["b"] is not None:
            b[j] = res["b"]
        ext[j] = bool(res["extrapolated"])
    return b, ext


def _family_pool_stats(model_point, model_boot, families, B=BITS_BOOT, seed=BITS_SEED, exclude_families=()):
    fams = sorted({families[m] for m in model_point} - set(exclude_families))
    if not fams:
        return None
    fam_point, fam_boot = {}, {}
    for f in fams:
        ms = [m for m in model_point if families[m] == f]
        fam_point[f] = float(np.mean([model_point[m] for m in ms]))
        fam_boot[f] = np.mean(np.stack([model_boot[m] for m in ms], axis=0), axis=0)
    fp = np.array([fam_point[f] for f in fams])
    point = float(fp.mean())
    F = len(fams)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, F, size=(B, F))
    fb = np.stack([fam_boot[f] for f in fams], axis=0)  # F x B
    pool_boot = fb[idx, np.arange(B)[:, None]].mean(axis=1)
    lo, hi = float(np.percentile(pool_boot, 2.5)), float(np.percentile(pool_boot, 97.5))
    if F > 1:
        sd = float(fp.std(ddof=1))
        tc = t_crit(F - 1)
        se = sd / math.sqrt(F)
        t_lo, t_hi = point - tc * se, point + tc * se
    else:
        sd = t_lo = t_hi = None
    share_models = float(np.mean([model_point[m] > 0 for m in model_point]))
    share_fams = float(np.mean([fam_point[f] > 0 for f in fams]))
    verdict = b1_verdict([{"model": m, "family": families[m], "delta": model_point[m]} for m in model_point],
                         lo, hi)["verdict"]
    if t_lo is not None and t_hi is not None:
        verdict_t = b1_verdict([{"model": m, "family": families[m], "delta": model_point[m]} for m in model_point],
                               t_lo, t_hi)["verdict"]
    else:
        verdict_t = None
    return {"point": point, "lo": lo, "hi": hi, "t_lo": t_lo, "t_hi": t_hi, "families": F,
            "by_family": fam_point, "share_positive": share_models, "share_families_positive": share_fams,
            "sd_between_families": sd, "verdict": verdict, "verdict_t": verdict_t,
            "family_points": fam_point, "pool_boot": pool_boot, "F": F, "fams": fams}


BITS_GRID_ROT = [8, 11, 16, 23, 32]


def get_curve(models_entry, model, corpus, variant, lang, target_lang, target_L, force_rot0=False):
    """Single-rotation or B-A1/B-A2 rotation-averaged curve from data only.

    For EN/UK targets L=16/8 on corpora where rotations 1,2 exist, KL sums per window are averaged
    across available rotations on the common scheme grid (B-A1), excluding schemes absent in any
    used rotation (e.g. u11 missing on NTREX rot0 for gpu1 models, B-A2). Target L=4 and other
    languages stay on rotation 0; B3 always uses rotation 0 (B-A2 item 6).
    """
    rots = models_entry["rots"]
    use_multi = (not force_rot0) and lang in ("eng", "ukr") and target_lang in ("eng", "ukr") and \
                target_L in (16, 8) and corpus in ("flores", "ntrex", "flores48") and len(rots) > 1
    if not use_multi:
        rows = rots.get(0)
        if rows is None:
            return None, []
        allowed = GRID_L if corpus == "flores" else BITS_GRID_ROT
        c = curve_matrices(rows, corpus, variant, lang, target_lang, allowed_Ls=allowed)
        return c, ([0] if c is not None else [])
    curves = {}
    for r, rows in sorted(rots.items()):
        c = curve_matrices(rows, corpus, variant, lang, target_lang, allowed_Ls=BITS_GRID_ROT)
        if c is not None:
            curves[r] = c
    if not curves:
        return None, []
    if len(curves) == 1:
        r = next(iter(curves))
        return {**curves[r], "rotations_used": [r]}, [r]
    # rotation 0 retains extra grid nodes (e.g. FLORES u3..u6, u64, u256) used for extrapolation;
    # values on Ls common to all rotations are the B-A1 average of window KL sums across rotations.
    base_rot = 0 if 0 in curves else min(curves)
    allowed_full = GRID_L if corpus == "flores" else BITS_GRID_ROT
    base = curve_matrices(rots[base_rot], corpus, variant, lang, target_lang, allowed_Ls=allowed_full)
    if base is None:
        base = curves[base_rot]
    wins = set(base["wins"])
    common_Ls = set(base["Ls"])
    for c in curves.values():
        wins &= set(c["wins"])
        common_Ls &= set(c["Ls"])
    wins, common_Ls = sorted(wins), sorted(common_Ls)
    if not wins or not common_Ls:
        return None, sorted(curves)
    ns0 = base["n_w"][[base["wins"].index(w) for w in wins]]
    ks, ns = [], []
    for r in sorted(curves):
        c = curves[r]
        wi = [c["wins"].index(w) for w in wins]
        li = [c["Ls"].index(L) for L in common_Ls]
        ks.append(c["kl_w"][np.ix_(li, wi)])
        ns.append(c["n_w"][wi])
    for nn in ns[1:]:
        if not np.array_equal(nn, ns0):
            raise ValueError(f"n differs across rotations: {corpus} {variant} {lang}")
    # assemble rows for every base L (common Ls averaged across rotations; other base Ls from rot 0)
    kl_rows, Ls_out = [], []
    for L in base["Ls"]:
        if L in common_Ls:
            j = common_Ls.index(L)
            kl_rows.append(np.mean([k[j] for k in ks], axis=0))
        else:
            kl_rows.append(base["kl_w"][base["Ls"].index(L)][[base["wins"].index(w) for w in wins]])
        Ls_out.append(L)
    kl = np.array(kl_rows, dtype=np.float64)
    nw = ns0
    return {"Ls": Ls_out, "kl_w": kl, "n_w": nw, "wins": wins,
            "point": {L: float(kl[i].sum() / nw.sum()) for i, L in enumerate(Ls_out)},
            "rotations_used": sorted(curves)}, sorted(curves)


def _scheme_curve(rows, corpus, variant, lang, scheme_prefix):
    sel = [r for r in rows if r["corpus"] == corpus and r["variant"] == variant and r["lang"] == lang
           and r["partner"] == "" and str(r["scheme"]).startswith(scheme_prefix)]
    if not sel:
        return None
    wins = sorted({r["window"] for r in sel})
    by = {r["window"]: (r["kl"], r["n"]) for r in sel}
    kl_w = np.array([[by[w][0] for w in wins]], dtype=np.float64)
    n_w = np.array([by[w][1] for w in wins], dtype=np.float64)
    return {"Ls": [1], "kl_w": kl_w, "n_w": n_w, "wins": wins,
            "point": {1: float(kl_w[0].sum() / n_w.sum())}}


def _ratio_boot(c_en, c_lang, L, idx_windows):
    ben = boot_kl_curve(c_en, idx_windows)
    bl = boot_kl_curve(c_lang, idx_windows)
    ie, il = c_en["Ls"].index(L), c_lang["Ls"].index(L)
    return bl[il] / ben[ie]


def compute_metric_32_vs_48_kl(models, idx_windows, point_delta):
    """KL-only independent check of B-A2 item 7 (32 vs 48 FLORES windows); engine dNLL rows are not in windows.csv."""
    out = {}
    for m in sorted(models):
        # require FLORES48 and q4_0 rows on rotation 0
        c_e48, _ = get_curve(models[m], m, "flores48", "a", "eng", "ukr", 16)
        c_u48, _ = get_curve(models[m], m, "flores48", "a", "ukr", "ukr", 16)
        if c_e48 is None or c_u48 is None:
            continue
        rows0 = models[m]["rots"][0]
        q_e32 = _scheme_curve(rows0, "flores", "a", "eng", "ggml:q4_0")
        q_u32 = _scheme_curve(rows0, "flores", "a", "ukr", "ggml:q4_0")
        q_e48 = _scheme_curve(rows0, "flores48", "a", "eng", "ggml:q4_0")
        q_u48 = _scheme_curve(rows0, "flores48", "a", "ukr", "ggml:q4_0")
        if None in (q_e32, q_u32, q_e48, q_u48):
            continue
        c_e32, _ = get_curve(models[m], m, "flores", "a", "eng", "ukr", 16)
        c_u32, _ = get_curve(models[m], m, "flores", "a", "ukr", "ukr", 16)
        rec = {}
        for tag, ce, cu, e40 in (("u16_flores", c_e32, c_u32, False), ("u16_flores48", c_e48, c_u48, False),
                                 ("q4_0_flores", q_e32, q_u32, True), ("q4_0_flores48", q_e48, q_u48, True)):
            corpus_key = "flores48" if tag.endswith("flores48") else "flores"
            L = 1 if e40 else 16
            pt = cu["point"][L] / ce["point"][L]
            if e40:
                # same windows: build index from the 32/48 window count
                W = len(ce["wins"])
                idx = idx_windows["flores"] if W == 32 else idx_windows["flores48"]
            else:
                idx = idx_windows["flores"] if tag.endswith("_flores") else idx_windows["flores48"]
            rb = _ratio_boot(ce, cu, L, idx)
            rec[tag] = {"kl_ratio": {"point": float(pt), "lo": float(np.percentile(rb, 2.5)),
                                      "hi": float(np.percentile(rb, 97.5))}}
        for tag, prefix in (("u16", "u16"), ("q4_0", "q4_0")):
            rp = rec[f"{prefix}_flores"]["kl_ratio"]["point"]
            r48 = rec[f"{prefix}_flores48"]["kl_ratio"]["point"]
            if prefix == "u16":
                ce32, cu32, ce48, cu48 = c_e32, c_u32, c_e48, c_u48
                L = 16
            else:
                ce32, cu32, ce48, cu48 = q_e32, q_u32, q_e48, q_u48
                L = 1
            rb32 = _ratio_boot(ce32, cu32, L, idx_windows["flores"])
            rb48 = _ratio_boot(ce48, cu48, L, idx_windows["flores48"])
            db = np.log(rb32) - np.log(rb48)
            rec[f"{prefix}_ln_kl_ratio_32_minus_48"] = {
                "point": float(math.log(rp) - math.log(r48)),
                "lo": float(np.percentile(db, 2.5)), "hi": float(np.percentile(db, 97.5))}
        for corpus in ("flores", "flores48"):
            pd = point_delta.get((m, corpus, "a", "ukr", 16))
            if pd and pd.get("delta") is not None:
                rec[f"delta16_{corpus}"] = {"point": pd["delta"]}
        out[m] = rec
    return {"note": "KL-only independent check of B-A2 item 7; rel_eng/rel_ukr/rel_gap require engine dNLL rows not in "
                   "windows.csv, so those and the agree/verdict flags were not independently recomputed",
            "models": out}


def common_curve_grid(c_en, c_lang):
    """Restrict the EN anchor and language curve to their common L grid / windows.

    On NTREX, models whose rotation-0 EN/UK curve lacks u11 (gpu1) also drop u11 from
    the other-language curve (B-A2 item 2: without L=11 in the average), so the two
    sides of delta share one grid.  No-op when grids/windows are identical.
    """
    Ls = sorted(set(c_en["Ls"]) & set(c_lang["Ls"]))
    wins = sorted(set(c_en["wins"]) & set(c_lang["wins"]))
    if not Ls or not wins:
        return c_en, c_lang
    out = []
    for c in (c_en, c_lang):
        li = [c["Ls"].index(L) for L in Ls]
        wi = [c["wins"].index(w) for w in wins]
        kl = c["kl_w"][np.ix_(li, wi)]
        nw = c["n_w"][wi]
        out.append({"Ls": Ls, "kl_w": kl, "n_w": nw, "wins": wins,
                    "point": {L: float(kl[i].sum() / nw.sum()) for i, L in enumerate(Ls)},
                    "rotations_used": c.get("rotations_used", [])})
    return out[0], out[1]


def compute_ukr_contrast(models, model_names, families, idx_windows, B=BITS_BOOT, seed=BITS_SEED):
    """Independent B-A2 item 4 contrast delta_UK - mean(delta_DE,delta_PL,delta_CS), same rotation set (rot 0)."""
    out = {}
    for corpus in ("flores", "ntrex"):
        if corpus not in idx_windows:
            continue
        for variant in ("a", "b"):
            mp, mb = {}, {}
            for m in model_names:
                dp, db = {}, {}
                ok = True
                for lang in ("ukr", "deu", "pol", "ces"):
                    ce, _ = get_curve(models[m], m, corpus, variant, "eng", lang, 16, force_rot0=True)
                    cl, _ = get_curve(models[m], m, corpus, variant, lang, lang, 16, force_rot0=True)
                    if not ce or not cl:
                        ok = False
                        break
                    ce, cl = common_curve_grid(ce, cl)
                    if 16 not in ce["point"] or 16 not in cl["point"]:
                        ok = False
                        break
                    dp[lang] = delta_curves(ce["point"], cl["point"], 16)["delta"]
                    be = boot_kl_curve(ce, idx_windows[corpus])
                    bl = boot_kl_curve(cl, idx_windows[corpus])
                    tb = be[ce["Ls"].index(16)]
                    b_en, _ = crossing_b_boot(ce["Ls"], be, tb)
                    b_l, _ = crossing_b_boot(cl["Ls"], bl, tb)
                    db[lang] = b_l - b_en
                if not ok or any(dp.get(x) is None for x in ("ukr", "deu", "pol", "ces")):
                    continue
                mp[m] = float(dp["ukr"] - np.mean([dp["deu"], dp["pol"], dp["ces"]]))
                mb[m] = db["ukr"] - np.mean([db["deu"], db["pol"], db["ces"]], axis=0)
            if not mp:
                continue
            st = _family_pool_stats(mp, mb, families, B=B, seed=seed)
            if st is None:
                continue
            out[f"{corpus}|{variant}"] = {
                "point": st["point"], "lo": st["lo"], "hi": st["hi"],
                "t_lo": st["t_lo"], "t_hi": st["t_hi"], "families": st["families"],
                "by_family": st["by_family"], "by_model": mp, "models": len(mp),
                "share_positive": st["share_positive"], "share_families_positive": st["share_families_positive"],
                "lower_ci_gt_0": bool(st["lo"] > 0),
            }
    return out


def analyze_bits(ref="origin/claude/2026-12-22-bits", B=BITS_BOOT, seed=BITS_SEED):
    models = load_bits_data(ref)
    model_names = sorted(models)
    families = {m: models[m]["family"] for m in model_names}
    # window index sample shared per corpus across all models/languages
    idx_windows = {}
    for corpus in ("flores", "ntrex", "flores48"):
        W = None
        for m in model_names:
            c0, _ = get_curve(models[m], m, corpus, "a", "eng", "ukr", 16)
            if c0 is not None:
                W = len(c0["wins"])
                break
        if W is None:
            continue
        idx_windows[corpus] = np.random.default_rng(seed).integers(0, W, size=(B, W))

    langs_all = sorted({r["lang"] for m in model_names for r in models[m]["rots"][0]
                        if r["lang"] != "eng"})
    point_delta = {}
    boot_delta = {}
    extrap_share = {}
    rotations_used = {}
    for m in model_names:
        for corpus in ("flores", "ntrex", "flores48"):
            if corpus not in idx_windows:
                continue
            targets = [16, 8, 4] if corpus == "flores" else [16, 8]
            for variant in ("a", "b"):
                for lang in langs_all:
                    for target_L in targets:
                        if corpus == "flores48" and lang != "ukr":
                            continue
                        c_en, rots_en = get_curve(models[m], m, corpus, variant, "eng", lang, target_L)
                        if c_en is None:
                            continue
                        cur, rots_lang = get_curve(models[m], m, corpus, variant, lang, lang, target_L)
                        if cur is None:
                            continue
                        c_en, cur = common_curve_grid(c_en, cur)
                        if target_L not in c_en["point"] or target_L not in cur["point"]:
                            continue
                        pt = delta_curves(c_en["point"], cur["point"], target_L)
                        key = (m, corpus, variant, lang, target_L)
                        point_delta[key] = pt
                        rotations_used[key] = len(set(rots_en) | set(rots_lang))
                        # bootstrap only for FT and NTREX pools (FLORES48 point delta only)
                        if corpus in ("flores", "ntrex"):
                            boot_en = boot_kl_curve(c_en, idx_windows[corpus])
                            boot_lang = boot_kl_curve(cur, idx_windows[corpus])
                            ien = c_en["Ls"].index(target_L)
                            target_boot = boot_en[ien]
                            b_en_b, ext_en = crossing_b_boot(c_en["Ls"], boot_en, target_boot)
                            b_lang_b, ext_lang = crossing_b_boot(cur["Ls"], boot_lang, target_boot)
                            d_b = b_lang_b - b_en_b
                            boot_delta[key] = d_b
                            extrap_share[key] = float(np.mean((ext_en | ext_lang) | ~np.isfinite(d_b)))
    # pools for B1/B2: FLORES and NTREX only (B-A2 item 7: FLORES48 not in B1)
    pools = {}
    for corpus in ("flores", "ntrex"):
        for variant in ("a", "b"):
            for lang in langs_all:
                for target_L in ([16, 8, 4] if corpus == "flores" else [16, 8]):
                    ms = [m for m in model_names if (m, corpus, variant, lang, target_L) in point_delta
                          and point_delta[(m, corpus, variant, lang, target_L)]["delta"] is not None]
                    if not ms:
                        continue
                    mp = {m: point_delta[(m, corpus, variant, lang, target_L)]["delta"] for m in ms}
                    mb = {m: boot_delta[(m, corpus, variant, lang, target_L)] for m in ms}
                    st = _family_pool_stats(mp, mb, families, B=B, seed=seed)
                    if st is None:
                        continue
                    loo = {}
                    for f in st["fams"]:
                        sub = _family_pool_stats(mp, mb, families, B=B, seed=seed, exclude_families=(f,))
                        if sub:
                            loo[f] = {k: sub[k] for k in ("point", "lo", "hi", "share_positive", "verdict")}
                    st["leave_one_family_out"] = loo
                    fam_adapt = {families[m] for m in ms if "mamaylm" in m or "bggpt" in m or "lapa" in m}
                    for tag, excl in (("without_qwen3", ("Qwen3",)), ("without_adapted", tuple(sorted(fam_adapt)))):
                        sub = _family_pool_stats(mp, mb, families, B=B, seed=seed, exclude_families=excl) if excl else st
                        if sub:
                            st[tag] = {k: sub[k] for k in ("point", "lo", "hi", "share_positive", "verdict")}
                    st_out = {k: v for k, v in st.items() if k not in ("pool_boot", "fam_boot")}
                    st_out["models"] = ms
                    st_out["interim"] = (len(ms) < 9 or st["families"] < 5)
                    st_out["missing_models_note"] = f"only {len(ms)} of closed pool of 14 models present; interim"
                    st_out["rotations_by_model"] = {m: rotations_used[(m, corpus, variant, lang, target_L)] for m in ms}
                    pools[(corpus, variant, lang, target_L)] = (st_out, st)
    # B2
    b2 = {}
    for corpus in ("flores", "ntrex"):
        for variant in ("a", "b"):
            for lang in langs_all:
                p16 = pools.get((corpus, variant, lang, 16))
                p8 = pools.get((corpus, variant, lang, 8))
                if not p16 or not p8:
                    continue
                s16, i16 = p16
                s8, i8 = p8
                diff_boot = i8["pool_boot"] - i16["pool_boot"]
                diff_point = s8["point"] - s16["point"]
                lo, hi = float(np.percentile(diff_boot, 2.5)), float(np.percentile(diff_boot, 97.5))
                fam_f = sorted(i16["fams"])
                fam_diff = np.array([s8["by_family"][f] - s16["by_family"][f] for f in fam_f])
                if len(fam_f) > 1:
                    sd = float(fam_diff.std(ddof=1))
                    tc = t_crit(len(fam_f) - 1)
                    se = sd / math.sqrt(len(fam_f))
                    t_lo, t_hi = float(diff_point - tc * se), float(diff_point + tc * se)
                else:
                    t_lo = t_hi = None
                v = b2_verdict(s8["point"], s16["point"], lo, hi)
                suffix = " (допуск більший за сам ефект)" if abs(diff_point) < 0.25 else ""
                rec = {"point": diff_point, "lo": lo, "hi": hi, "t_lo": t_lo, "t_hi": t_hi,
                       "families": len(fam_f), "by_family": {f: float(s8["by_family"][f] - s16["by_family"][f]) for f in fam_f},
                       "verdict": v["verdict"] + suffix if v["verdict"] in ("підтверджено", "спростовано") else v["verdict"],
                       "relative_to_delta16": (diff_point / s16["point"]) if s16["point"] else None,
                       "delta8": s8["point"], "delta16": s16["point"]}
                if corpus == "flores" and (corpus, variant, lang, 4) in pools:
                    s4, i4 = pools[(corpus, variant, lang, 4)]
                    d4_b = i4["pool_boot"] - i16["pool_boot"]
                    rec["L4_minus_L16"] = {"point": s4["point"] - s16["point"],
                                           "lo": float(np.percentile(d4_b, 2.5)), "hi": float(np.percentile(d4_b, 97.5)),
                                           "relative_to_delta16": (s4["point"] - s16["point"]) / s16["point"] if s16["point"] else None}
                b2[(corpus, variant, lang)] = rec
    # B3: rotation 0 on both sides (B-A2 item 6); L* from FLORES rot-0 delta at target 16
    b3 = {"models": {}, "a": {}, "b": {}}
    for m in model_names:
        # rotation-0 FLORES delta for B3/L*
        c_en0, _ = get_curve(models[m], m, "flores", "a", "eng", "ukr", 16, force_rot0=True)
        c_uk0, _ = get_curve(models[m], m, "flores", "a", "ukr", "ukr", 16, force_rot0=True)
        if not c_en0 or not c_uk0:
            continue
        d_fl = delta_curves(c_en0["point"], c_uk0["point"], 16)["delta"]
        if d_fl is None:
            continue
        Lstar = l_star_for(d_fl)
        b3["models"][m] = {"L_star": Lstar, "delta_flores_rot0": d_fl}
        rows = models[m]["rots"][0]
        for variant in ("a", "b"):
            # unrestricted L* nodes on NTREX rot 0 (same as our earlier validated B3 core)
            c_en = curve_matrices(rows, "ntrex", variant, "eng", "ukr")
            c_uk = curve_matrices(rows, "ntrex", variant, "ukr", "ukr")
            if not c_en or not c_uk or 16 not in c_en["point"] or 16 not in c_uk["point"]:
                continue
            Ls_uk = c_uk["point"]
            kl_uk_star = Ls_uk[Lstar] if Lstar in Ls_uk else kl_at(c_uk["point"], Lstar)
            before = c_uk["point"][16] / c_en["point"][16]
            after = kl_uk_star / c_en["point"][16]
            idx = idx_windows["ntrex"]
            ben = boot_kl_curve(c_en, idx)
            buk = boot_kl_curve(c_uk, idx)
            i_en16 = c_en["Ls"].index(16)
            i_uk16 = c_uk["Ls"].index(16)
            before_b = buk[i_uk16] / ben[i_en16]
            if Lstar in c_uk["Ls"]:
                uk_star_b = buk[c_uk["Ls"].index(Lstar)]
            else:
                xs = np.log2(np.asarray(c_uk["Ls"], dtype=float))
                ly = np.log(buk)
                x = math.log2(float(Lstar))
                j = int(np.searchsorted(xs, x) - 1)
                j = max(0, min(len(xs) - 2, j))
                if xs[j] == xs[j + 1]:
                    uk_star_b = buk[j]
                else:
                    frac = (x - xs[j]) / (xs[j + 1] - xs[j])
                    uk_star_b = np.exp(ly[j] + frac * (ly[j + 1] - ly[j]))
            after_b = uk_star_b / ben[i_en16]
            b3["models"][m][f"before_{variant}"] = {
                "point": float(before), "lo": float(np.percentile(before_b, 2.5)), "hi": float(np.percentile(before_b, 97.5))}
            b3["models"][m][f"after_{variant}"] = {
                "point": float(after), "lo": float(np.percentile(after_b, 2.5)), "hi": float(np.percentile(after_b, 97.5))}
    for variant in ("a", "b"):
        vals = {m: rec[f"after_{variant}"]["point"] for m, rec in b3["models"].items() if f"after_{variant}" in rec}
        before_vals = {m: rec[f"before_{variant}"]["point"] for m, rec in b3["models"].items() if f"before_{variant}" in rec}
        n = len(vals)
        if not n:
            continue
        inside = sum(1 for v in vals.values() if 0.8 <= v <= 1.25)
        inside_before = sum(1 for m, v in before_vals.items() if 0.8 <= v <= 1.25)
        nontrivial = {m: v for m, v in vals.items() if not (0.8 <= before_vals[m] <= 1.25)}
        nontrivial_inside = sum(1 for v in nontrivial.values() if 0.8 <= v <= 1.25)
        if 3 * inside >= 2 * n:
            verdict = "підтверджено"
        elif 3 * inside < n:
            verdict = "спростовано"
        else:
            verdict = "невизначено"
        if len(nontrivial) < 3:
            verdict_rest = "перенос майже не перевірено"
        elif 3 * nontrivial_inside >= 2 * len(nontrivial):
            verdict_rest = "підтверджено"
        elif 3 * nontrivial_inside < len(nontrivial):
            verdict_rest = "спростовано"
        else:
            verdict_rest = "невизначено"
        b3[variant] = {
            "share_inside": inside / n, "inside": inside, "of": n, "inside_before": inside_before,
            "nontrivial_inside": nontrivial_inside, "nontrivial_of": len(nontrivial),
            "mean_abs_ln_before": float(np.mean([abs(math.log(v)) for v in before_vals.values()])),
            "mean_abs_ln_after": float(np.mean([abs(math.log(v)) for v in vals.values()])),
            "verdict": verdict, "verdict_nontrivial": verdict_rest,
        }
    if b3["a"] and b3["b"]:
        b3["verdict"] = "підтверджено" if b3["a"]["verdict"] == b3["b"]["verdict"] == "підтверджено" else "невизначено"
    metric = compute_metric_32_vs_48_kl(models, idx_windows, point_delta)
    contrast = compute_ukr_contrast(models, model_names, families, idx_windows, B=B, seed=seed)
    ref_commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", ref], text=True).strip()
    return {
        "status": "independent check of bits PLAN B1-B3 from data only; bits code not read",
        "bits_ref": ref, "bits_ref_commit": ref_commit,
        "models": {m: {"family": models[m]["family"], "rotations": sorted(models[m]["rots"]),
                       "windows_sha256": models[m]["windows_sha256"]}
                   for m in model_names},
        "bootstrap_reps": B, "seed": seed,
        "point_delta": {"/".join(k[:4]) + f"/L{k[4]}": {kk: vv for kk, vv in v.items() if kk in
                        ("delta", "b_en", "b_lang", "extrapolated", "en_why", "lang_why")}
                        for k, v in point_delta.items()},
        "rotations_used": {"/".join(k[:4]) + f"/L{k[4]}": v for k, v in rotations_used.items()},
        "extrapolated_share": {"/".join(k[:4]) + f"/L{k[4]}": v for k, v in extrap_share.items()},
        "B1": {f"{c}|{v}|{l}|L{t}": s for (c, v, l, t), (s, _full) in pools.items()},
        "B2": {f"{c}|{v}|{l}": s for (c, v, l), s in b2.items()},
        "B3": b3,
        "metric_32_vs_48_kl_only": metric,
        "ukr_minus_mean_deu_pol_ces": contrast,
    }


def compare_with_bits_outputs(ours, ref="origin/claude/2026-12-22-bits", root="results/2026-12-22_bits"):
    """Compare our independent B1-B3 with their committed OUTPUT files (not code)."""
    comp = {"note": "compared with committed outputs pool.csv / delta.csv / verdicts.json / data/*/lstar.json; code not read"}
    # their pool.csv
    try:
        their_pool = {}
        for r in csv.DictReader(__import__("io").StringIO(_git_text(ref, root + "/pool.csv"))):
            their_pool[(r["corpus"], r["variant"], r["lang"], int(r["target_L"]))] = {
                k: float(r[k]) for k in ("delta", "lo", "hi", "t_lo", "t_hi")}
            their_pool[(r["corpus"], r["variant"], r["lang"], int(r["target_L"]))]["verdict"] = r["b1_rule_applied"]
        diffs = []
        for key, rec in ours["B1"].items():
            c, v, l, t = key.split("|")
            t = int(t[1:])
            if key.endswith("|ukr") or True:
                if (c, v, l, t) in their_pool:
                    tp = their_pool[(c, v, l, t)]
                    diffs.append({"key": key, "our_point": rec["point"], "their_point": tp["delta"],
                                  "d_point": rec["point"] - tp["delta"],
                                  "our_lo": rec["lo"], "their_lo": tp["lo"], "d_lo": rec["lo"] - tp["lo"],
                                  "our_hi": rec["hi"], "their_hi": tp["hi"], "d_hi": rec["hi"] - tp["hi"],
                                  "our_verdict": rec["verdict"], "their_verdict": tp["verdict"]})
        comp["B1_pool"] = {
            "n_compared": len(diffs),
            "max_abs_d_point": max((abs(d["d_point"]) for d in diffs), default=None),
            "max_abs_d_lo": max((abs(d["d_lo"]) for d in diffs), default=None),
            "max_abs_d_hi": max((abs(d["d_hi"]) for d in diffs), default=None),
            "verdict_matches": sum(1 for d in diffs if d["our_verdict"] == d["their_verdict"]),
            "rows": diffs,
        }
    except Exception as e:  # noqa: BLE001
        comp["B1_pool"] = {"error": repr(e)}
    # their delta.csv point deltas and lstar
    try:
        their_delta = {}
        for r in csv.DictReader(__import__("io").StringIO(_git_text(ref, root + "/delta.csv"))):
            their_delta[(r["model"], r["corpus"], r["variant"], r["lang"], int(r["target_L"]))] = float(r["delta"])
        diffs = []
        for key, rec in ours["point_delta"].items():
            m, c, v, l, t = key.split("/")
            t = int(t[1:])
            if (m, c, v, l, t) in their_delta and rec.get("delta") is not None:
                diffs.append({"key": key, "our_delta": rec["delta"], "their_delta": their_delta[(m, c, v, l, t)],
                              "d": rec["delta"] - their_delta[(m, c, v, l, t)]})
        comp["delta_points"] = {
            "n_compared": len(diffs),
            "max_abs_delta": max((abs(x["d"]) for x in diffs), default=None),
            "median_abs_delta": float(np.median([abs(x["d"]) for x in diffs])) if diffs else None,
            "rows": [x for x in diffs if abs(x["d"]) > 1e-4][:20],
        }
    except Exception as e:  # noqa: BLE001
        comp["delta_points"] = {"error": repr(e)}
    # lstar (all languages in committed lstar.json; ukr against B3 rot0, others against FLORES a L16)
    try:
        lstar_mismatch = {}
        lstar_entries = 0
        lstar_files = {}
        prefix = root + "/data/"
        for f in _git_files(ref):
            if f.startswith(prefix) and f.endswith("/lstar.json") and ".rot" not in f:
                dirname = f.rsplit("/", 2)[-2]
                for suf in (".legacy32", ".fp32"):
                    if dirname.endswith(suf):
                        dirname = dirname[:-len(suf)]
                        break
                lstar_files[dirname] = f
        lstar_missing_ukr = []
        for m, f in sorted(lstar_files.items()):
            try:
                their = json.loads(_git_text(ref, f))
            except Exception:
                continue
            if "ukr" not in their:
                lstar_missing_ukr.append(m)
            for lang, entry in their.items():
                if lang == "eng":
                    continue
                if lang == "ukr":
                    rec = ours["B3"]["models"].get(m)
                    if not rec:
                        continue
                    our_delta = rec["delta_flores_rot0"]
                    our_L = rec["L_star"]
                else:
                    pd = ours["point_delta"].get(f"{m}/flores/a/{lang}/L16")
                    if not pd or pd.get("delta") is None:
                        continue
                    our_delta = pd["delta"]
                    our_L = l_star_for(our_delta)
                lstar_entries += 1
                if entry.get("L") != our_L:
                    lstar_mismatch.setdefault(m, {})[lang] = {"our_L": our_L, "their_L": entry.get("L")}
                if abs(float(entry.get("delta", 0.0)) - float(our_delta)) > 1e-4:
                    lstar_mismatch.setdefault(m, {})[lang] = {
                        "our_L": our_L, "their_L": entry.get("L"),
                        "our_delta": our_delta, "their_delta": entry.get("delta")}
        comp["lstar"] = {"mismatches": lstar_mismatch, "lstar_files": sorted(lstar_files),
                         "n_entries_compared": lstar_entries,
                         "their_lstar_without_ukr": lstar_missing_ukr}
    except Exception as e:  # noqa: BLE001
        comp["lstar"] = {"error": repr(e)}
    # verdicts.json B1/B2/B3
    try:
        their_v = json.loads(_git_text(ref, root + "/verdicts.json"))
        b1v = []
        for key, rec in ours["B1"].items():
            c, v, l, t = key.split("|")
            if l != "ukr" or not key.endswith("|L16"):
                continue
            tv = their_v.get("B1", {}).get(c, {}).get(v, {})
            if tv:
                b1v.append({"corpus": c, "variant": v, "our_point": rec["point"], "their_point": tv.get("point"),
                            "our_lo": rec["lo"], "their_lo": tv.get("lo"), "our_hi": rec["hi"], "their_hi": tv.get("hi"),
                            "our_t_lo": rec.get("t_lo"), "their_t_lo": tv.get("t_lo"),
                            "our_t_hi": rec.get("t_hi"), "their_t_hi": tv.get("t_hi"),
                            "our_verdict": rec["verdict"], "their_verdict": tv.get("verdict"),
                            "our_verdict_t": rec.get("verdict_t"), "their_verdict_t": tv.get("verdict_t")})
        b2v = []
        for key, rec in ours["B2"].items():
            c, v, l = key.split("|")
            if l != "ukr":
                continue
            tv = their_v.get("B2", {}).get(c, {}).get(v, {})
            if tv:
                row = {"corpus": c, "variant": v, "our_point": rec["point"], "their_point": tv.get("point"),
                       "our_lo": rec["lo"], "their_lo": tv.get("lo"), "our_hi": rec["hi"], "their_hi": tv.get("hi"),
                       "our_t_lo": rec.get("t_lo"), "their_t_lo": tv.get("t_lo"),
                       "our_t_hi": rec.get("t_hi"), "their_t_hi": tv.get("t_hi"),
                       "our_verdict": rec["verdict"], "their_verdict": tv.get("verdict"),
                       "our_relative": rec.get("relative_to_delta16"), "their_relative": tv.get("relative_to_delta16")}
                if rec.get("L4_minus_L16") and tv.get("L4_minus_L16"):
                    for fld in ("point", "lo", "hi"):
                        row[f"our_L4_{fld}"] = rec["L4_minus_L16"].get(fld)
                        row[f"their_L4_{fld}"] = tv["L4_minus_L16"].get(fld)
                base = lambda x: str(x).split(" (")[0]
                row["our_verdict_base"] = base(rec["verdict"])
                row["their_verdict_base"] = base(tv.get("verdict"))
                row["base_verdict_match"] = row["our_verdict_base"] == row["their_verdict_base"]
                row["suffix_match"] = rec["verdict"] == tv.get("verdict")
                b2v.append(row)
        b3v = []
        for v in ("a", "b"):
            o = ours["B3"].get(v, {})
            tv = their_v.get("B3", {}).get(v, {})
            if o and tv:
                b3v.append({"variant": v, "our": o, "their": tv})
        b3m = []
        for m, rec in ours["B3"]["models"].items():
            tv = their_v.get("B3", {}).get("models", {}).get(m, {})
            if not tv:
                continue
            row = {"model": m, "our_L_star": rec["L_star"], "their_L_star": tv.get("L_star"),
                   "our_delta_flores": rec["delta_flores_rot0"], "their_delta_flores": tv.get("delta_flores_rot0")}
            for v in ("a", "b"):
                for key in (f"before_{v}", f"after_{v}"):
                    if key in rec and key in tv:
                        row[f"{key}_d_point"] = rec[key]["point"] - tv[key]["point"]
                        row[f"{key}_d_lo"] = rec[key]["lo"] - tv[key]["lo"]
                        row[f"{key}_d_hi"] = rec[key]["hi"] - tv[key]["hi"]
            b3m.append(row)
        comp["verdicts_json"] = {"B1": b1v, "B2": b2v, "B3": b3v, "B3_models": b3m}
    except Exception as e:  # noqa: BLE001
        comp["verdicts_json"] = {"error": repr(e)}
    # metric_32_vs_48 KL-only comparison
    try:
        their_v = json.loads(_git_text(ref, root + "/verdicts.json"))
        their_m = their_v.get("metric_32_vs_48", {}).get("models", {})
        rows = []
        for m, rec in ours.get("metric_32_vs_48_kl_only", {}).get("models", {}).items():
            tm = their_m.get(m)
            if not tm:
                continue
            row = {"model": m}
            for key in ("u16_flores", "u16_flores48", "q4_0_flores", "q4_0_flores48"):
                if key in rec and key in tm:
                    for field in ("point", "lo", "hi"):
                        row[f"{key}_{field}_d"] = rec[key]["kl_ratio"][field] - tm[key]["kl_ratio"][field]
            for key in ("u16_ln_kl_ratio_32_minus_48", "q4_0_ln_kl_ratio_32_minus_48"):
                if key in rec and key in tm:
                    for field in ("point", "lo", "hi"):
                        row[f"{key}_{field}_d"] = rec[key][field] - tm[key][field]
            for key in ("delta16_flores", "delta16_flores48"):
                if key in rec and key in tm:
                    row[f"{key}_point_d"] = rec[key]["point"] - tm[key]["point"]
            rows.append(row)
        point_ds = [abs(v) for r in rows for k, v in r.items() if k.endswith("_point_d")]
        ci_ds = [abs(v) for r in rows for k, v in r.items() if k.endswith("_lo_d") or k.endswith("_hi_d")]
        comp["metric_32_vs_48_kl_only"] = {
            "n_models": len(rows), "max_abs_point_d": max(point_ds) if point_ds else None,
            "max_abs_ci_d": max(ci_ds) if ci_ds else None, "rows": rows}
    except Exception as e:  # noqa: BLE001
        comp["metric_32_vs_48_kl_only"] = {"error": repr(e)}
    # B-A2 item 4 contrast comparison
    try:
        their_v = json.loads(_git_text(ref, root + "/verdicts.json"))
        rows = []
        for key, rec in ours.get("ukr_minus_mean_deu_pol_ces", {}).items():
            corpus, variant = key.split("|")
            tv = their_v.get("B1", {}).get(corpus, {}).get("ukr_minus_mean_deu_pol_ces", {}).get(variant)
            if not tv:
                continue
            rows.append({"key": key, "our_point": rec["point"], "their_point": tv.get("point"),
                         "d_point": rec["point"] - tv.get("point"),
                         "d_lo": rec["lo"] - tv.get("lo"), "d_hi": rec["hi"] - tv.get("hi"),
                         "d_t_lo": (rec["t_lo"] - tv["t_lo"]) if rec.get("t_lo") is not None and tv.get("t_lo") is not None else None,
                         "d_t_hi": (rec["t_hi"] - tv["t_hi"]) if rec.get("t_hi") is not None and tv.get("t_hi") is not None else None,
                         "our_lower_ci_gt_0": rec.get("lower_ci_gt_0"),
                         "their_may_say": their_v.get("B1", {}).get(corpus, {}).get("may_say_ukrainian_needs_more_bits")})
        comp["contrast_ukr_minus_mean"] = {
            "n_cells": len(rows),
            "max_abs_point_d": max((abs(r["d_point"]) for r in rows), default=None),
            "max_abs_ci_d": max((max(abs(r["d_lo"]), abs(r["d_hi"])) for r in rows), default=None),
            "rows": rows}
    except Exception as e:  # noqa: BLE001
        comp["contrast_ukr_minus_mean"] = {"error": repr(e)}
    return comp


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Independent delta analyzer / synthetic self-test (bits PLAN only)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--analyze-bits", action="store_true",
                    help="read only data files from the bits branch result/2026-12-22_bits/data and compute B1-B3")
    ap.add_argument("--bits-ref", default="origin/claude/2026-12-22-bits")
    ap.add_argument("--compare", action="store_true", help="also compare with their committed outputs (not code)")
    a = ap.parse_args(argv)
    if a.analyze_bits:
        ours = analyze_bits(a.bits_ref)
        out = {"our_results": ours}
        if a.compare:
            out["comparison_with_bits_outputs"] = compare_with_bits_outputs(ours, a.bits_ref)
        text = json.dumps(out, indent=1, ensure_ascii=False)
        if a.out:
            pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(a.out).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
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
