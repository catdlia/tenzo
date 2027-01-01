#!/usr/bin/env python3
"""Blind independent recount of top-1 flip rates on sibling pairs.

Uses only Python stdlib and numpy (zero imports from scripts/bits_* or ds).
Reads raw CSVs directly from git commit 817032ca (never reads PLAN.md or flips/).

Usage:
    python3 recount_flips.py --selftest
    python3 recount_flips.py
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import pathlib
import subprocess
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = DIR.parents[2]
DATA_COMMIT = "817032ca"
N_WINDOWS = 32
B_DRAWS = 10000
SEED = 20270101
CACHE_LEVELS = (16, 8)


def git_show(rev: str, path: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "show", f"{rev}:{path}"],
        text=True,
    )


def make_boot_counts(rng: np.random.Generator, n_win: int = N_WINDOWS, b_draws: int = B_DRAWS) -> np.ndarray:
    idx = rng.integers(0, n_win, size=(b_draws, n_win))
    counts = np.zeros((b_draws + 1, n_win), dtype=np.float64)
    counts[0] = 1.0
    np.add.at(counts, (np.repeat(np.arange(1, b_draws + 1), n_win), idx.ravel()), 1.0)
    return counts


def ci95(arr: np.ndarray) -> Dict[str, float]:
    pt = float(arr[0])
    lo, hi = np.percentile(arr[1:], [2.5, 97.5])
    return {"point": pt, "lo": float(lo), "hi": float(hi)}


def load_cache_model(bucket: str, mdir: str) -> Dict[Tuple[str, str, str], Tuple[np.ndarray, np.ndarray]]:
    """Return {(corpus, lang, scheme): (n[32], top1[32])} for variant='a', partner=''."""
    path = f"results/2026-12-22_{bucket}/data/{mdir}/windows.csv"
    raw = git_show(DATA_COMMIT, path)
    tmp: Dict[Tuple[str, str, str], Dict[int, Tuple[float, float]]] = {}
    for r in csv.DictReader(io.StringIO(raw)):
        if r.get("variant") != "a" or (r.get("partner") or "") != "":
            continue
        if r["corpus"] not in ("ntrex", "wmt24pp"):
            continue
        if r["scheme"] not in ("u16", "u8"):
            continue
        w = int(r["window"])
        n_v = float(r["n"])
        t_v = float(r["top1"])
        if not (0 <= w < N_WINDOWS and n_v > 0 and 0 <= t_v <= n_v):
            raise ValueError(f"Invalid row in {path}: {r}")
        key = (r["corpus"], r["lang"], r["scheme"])
        bucket_w = tmp.setdefault(key, {})
        if w in bucket_w:
            raise ValueError(f"Duplicate window in {path}: {key} w={w}")
        bucket_w[w] = (n_v, t_v)
    out: Dict[Tuple[str, str, str], Tuple[np.ndarray, np.ndarray]] = {}
    for key, wm in tmp.items():
        if len(wm) != N_WINDOWS:
            raise ValueError(f"Incomplete windows in {path} {key}: {len(wm)}")
        out[key] = (
            np.array([wm[w][0] for w in range(N_WINDOWS)], dtype=np.float64),
            np.array([wm[w][1] for w in range(N_WINDOWS)], dtype=np.float64),
        )
    return out


def load_wq_model(subdir: str, mdir: str) -> Dict[Tuple[str, str, str], Tuple[np.ndarray, np.ndarray]]:
    """Return {('ntrex', lang, scheme): (n[32], top1_changes[32])}."""
    pfx = f"results/2026-12-22_support/{subdir}/{mdir}"
    files = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "ls-tree", "--name-only", DATA_COMMIT, f"{pfx}/"],
        text=True,
    ).splitlines()
    out: Dict[Tuple[str, str, str], Tuple[np.ndarray, np.ndarray]] = {}
    for fp in sorted(files):
        name = fp.rsplit("/", 1)[-1]
        if not (name.startswith("ntrexwq_") and name.endswith(".csv")):
            continue
        raw = git_show(DATA_COMMIT, fp)
        tmp: Dict[Tuple[str, str, str], Dict[int, Tuple[float, float]]] = {}
        for r in csv.DictReader(io.StringIO(raw)):
            if r["scheme"] not in ("w16", "w8"):
                continue
            w = int(r["window"])
            n_v = float(r["n"])
            t_v = float(r["top1_changes"])
            if not (0 <= w < N_WINDOWS and n_v > 0 and 0 <= t_v <= n_v):
                raise ValueError(f"Invalid row in {fp}: {r}")
            key = ("ntrex", r["lang"], r["scheme"])
            bucket_w = tmp.setdefault(key, {})
            if w in bucket_w:
                raise ValueError(f"Duplicate window in {fp}: {key} w={w}")
            bucket_w[w] = (n_v, t_v)
        for key, wm in tmp.items():
            if len(wm) != N_WINDOWS:
                raise ValueError(f"Incomplete windows in {fp} {key}: {len(wm)}")
            out[key] = (
                np.array([wm[w][0] for w in range(N_WINDOWS)], dtype=np.float64),
                np.array([wm[w][1] for w in range(N_WINDOWS)], dtype=np.float64),
            )
    return out


def compute_pair_entry(
    data_a: Dict[Tuple[str, str, str], Tuple[np.ndarray, np.ndarray]],
    data_b: Dict[Tuple[str, str, str], Tuple[np.ndarray, np.ndarray]],
    corpus: str,
    scheme: str,
    lang_x: str,
    lang_y: str,
    C: np.ndarray,
    untaught_override: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    n_eng_a = data_a[(corpus, "eng", scheme)][0]
    n_eng_b = data_b[(corpus, "eng", scheme)][0]
    if not np.array_equal(n_eng_a, n_eng_b):
        raise ValueError(f"n_eng mismatch for {corpus} {scheme}")
    den_eng = C @ n_eng_a

    def rates(data, lang):
        n_v, t_v = data[(corpus, lang, scheme)]
        num = C @ t_v
        den = C @ n_v
        return 100.0 * num / den, 100.0 * num / den_eng

    langs_a = {l for (c, l, s) in data_a if c == corpus and s == scheme}
    langs_b = {l for (c, l, s) in data_b if c == corpus and s == scheme}
    common = sorted(langs_a & langs_b)
    if untaught_override is not None:
        untaught = [l for l in untaught_override if l not in ("eng", lang_x, lang_y)]
        for l in untaught:
            if l not in common:
                raise ValueError(f"Override untaught lang {l} missing from {common}")
    else:
        untaught = [l for l in common if l not in ("eng", lang_x, lang_y)]

    # Check if sibling token counts match for all common languages
    tok_equal_xy = (
        np.array_equal(data_a[(corpus, lang_x, scheme)][0], data_b[(corpus, lang_x, scheme)][0])
        and np.array_equal(data_a[(corpus, lang_y, scheme)][0], data_b[(corpus, lang_y, scheme)][0])
    )

    f_tok_a: Dict[str, np.ndarray] = {}
    f_tok_b: Dict[str, np.ndarray] = {}
    f_eng_a: Dict[str, np.ndarray] = {}
    f_eng_b: Dict[str, np.ndarray] = {}
    for l in [lang_x, lang_y] + untaught:
        f_tok_a[l], f_eng_a[l] = rates(data_a, l)
        f_tok_b[l], f_eng_b[l] = rates(data_b, l)

    def pair_stats(fa, fb, u, v):
        # Positive pp = sibling flips more than own model
        pp = 0.5 * ((fb[u] - fa[u]) + (fa[v] - fb[v]))
        # Ratio own / sibling (< 1 = own model flips less)
        r = np.sqrt((fa[u] / fb[u]) * (fb[v] / fa[v]))
        return pp, r

    eff_tok_pp, eff_tok_r = pair_stats(f_tok_a, f_tok_b, lang_x, lang_y)
    eff_eng_pp, eff_eng_r = pair_stats(f_eng_a, f_eng_b, lang_x, lang_y)

    r_inv_diff = float(np.max(np.abs(eff_tok_r - eff_eng_r)))
    if tok_equal_xy and r_inv_diff >= 1e-13:
        raise AssertionError(f"Ratio invariance failed: diff={r_inv_diff}")

    placebo: Dict[str, object]
    if len(untaught) < 2:
        placebo = {"available": False, "untaught_langs": untaught, "n_ordered_pairs": 0}
    else:
        ordered = [(u, v) for u in untaught for v in untaught if u != v]
        tok_pps = []
        eng_pps = []
        tok_rs = []
        eng_rs = []
        for u, v in ordered:
            tp, tr = pair_stats(f_tok_a, f_tok_b, u, v)
            ep, er = pair_stats(f_eng_a, f_eng_b, u, v)
            tok_pps.append(tp)
            tok_rs.append(tr)
            eng_pps.append(ep)
            eng_rs.append(er)
        M_tok_pp = np.stack(tok_pps, axis=0)
        M_eng_pp = np.stack(eng_pps, axis=0)
        M_tok_r = np.stack(tok_rs, axis=0)
        M_eng_r = np.stack(eng_rs, axis=0)

        i_tp = int(np.argmax(M_tok_pp[:, 0]))
        i_ep = int(np.argmax(M_eng_pp[:, 0]))
        i_tr = int(np.argmin(M_tok_r[:, 0]))
        i_er = int(np.argmin(M_eng_r[:, 0]))

        placebo = {
            "available": True,
            "untaught_langs": untaught,
            "n_ordered_pairs": len(ordered),
            "per_token_pp": {
                "argmax_pair": list(ordered[i_tp]),
                "fixed_pair_ci": ci95(M_tok_pp[i_tp]),
                "draw_max_ci": ci95(M_tok_pp.max(axis=0)),
            },
            "per_100eng_pp": {
                "argmax_pair": list(ordered[i_ep]),
                "fixed_pair_ci": ci95(M_eng_pp[i_ep]),
                "draw_max_ci": ci95(M_eng_pp.max(axis=0)),
            },
            "per_token_ratio_own_over_sib": {
                "argmin_pair": list(ordered[i_tr]),
                "fixed_pair_min_ci": ci95(M_tok_r[i_tr]),
                "draw_min_ci": ci95(M_tok_r.min(axis=0)),
                "reciprocal_max_pt": float(1.0 / M_tok_r[i_tr, 0]),
            },
            "per_100eng_ratio_own_over_sib": {
                "argmin_pair": list(ordered[i_er]),
                "fixed_pair_min_ci": ci95(M_eng_r[i_er]),
                "draw_min_ci": ci95(M_eng_r.min(axis=0)),
                "reciprocal_max_pt": float(1.0 / M_eng_r[i_er, 0]),
            },
        }

    return {
        "tok_equal_xy": bool(tok_equal_xy),
        "ratio_tok_vs_100eng_max_diff": r_inv_diff,
        "effect_per_token_pp": ci95(eff_tok_pp),
        "effect_per_100eng_pp": ci95(eff_eng_pp),
        "ratio_per_token_own_over_sib": ci95(eff_tok_r),
        "ratio_per_100eng_own_over_sib": ci95(eff_eng_r),
        "placebo": placebo,
        "single_langs": {
            "x_own_per_token": float(f_tok_a[lang_x][0]),
            "x_sib_per_token": float(f_tok_b[lang_x][0]),
            "y_own_per_token": float(f_tok_b[lang_y][0]),
            "y_sib_per_token": float(f_tok_a[lang_y][0]),
            "x_own_per_100eng": float(f_eng_a[lang_x][0]),
            "x_sib_per_100eng": float(f_eng_b[lang_x][0]),
            "y_own_per_100eng": float(f_eng_b[lang_y][0]),
            "y_sib_per_100eng": float(f_eng_a[lang_y][0]),
        },
    }


def run_selftest() -> None:
    # Synthetic 32-window analytic check
    C = make_boot_counts(np.random.default_rng(12345), n_win=N_WINDOWS, b_draws=200)
    assert C.shape == (201, 32)
    assert np.all(C[0] == 1.0)
    assert np.all(C[1:].sum(axis=1) == 32.0)

    def mk(n_val, t_val):
        return (np.full(32, n_val, dtype=np.float64), np.full(32, t_val, dtype=np.float64))

    # A taught ukr, B taught bul; untaught: ces, tur
    # f(A, ukr)=10%, f(B, ukr)=20%; f(B, bul)=12%, f(A, bul)=24%
    # per-token n_ukr=200, n_bul=150, n_eng=100
    da = {
        ("ntrex", "eng", "u16"): mk(100, 5),
        ("ntrex", "ukr", "u16"): mk(200, 20),  # 10% tok, 20% per 100eng
        ("ntrex", "bul", "u16"): mk(150, 36),  # 24% tok, 36% per 100eng
        ("ntrex", "ces", "u16"): mk(100, 10),  # 10%
        ("ntrex", "tur", "u16"): mk(100, 15),  # 15%
    }
    db = {
        ("ntrex", "eng", "u16"): mk(100, 6),
        ("ntrex", "ukr", "u16"): mk(200, 40),  # 20% tok, 40% per 100eng
        ("ntrex", "bul", "u16"): mk(150, 18),  # 12% tok, 18% per 100eng
        ("ntrex", "ces", "u16"): mk(100, 14),  # 14%
        ("ntrex", "tur", "u16"): mk(100, 13),  # 13%
    }
    res = compute_pair_entry(da, db, "ntrex", "u16", "ukr", "bul", C)
    # eff_tok_pp = 0.5 * ((20-10) + (24-12)) = 11.0
    # eff_eng_pp = 0.5 * ((40-20) + (36-18)) = 19.0
    # ratio = sqrt((10/20) * (12/24)) = 0.5
    # placebo (u=ces, v=tur): 0.5 * ((14-10) + (15-13)) = 3.0; ratio = sqrt((10/14)*(13/15))
    assert math.isclose(res["effect_per_token_pp"]["point"], 11.0, abs_tol=1e-12)
    assert math.isclose(res["effect_per_100eng_pp"]["point"], 19.0, abs_tol=1e-12)
    assert math.isclose(res["ratio_per_token_own_over_sib"]["point"], 0.5, abs_tol=1e-12)
    assert math.isclose(res["ratio_per_100eng_own_over_sib"]["point"], 0.5, abs_tol=1e-12)
    pl = res["placebo"]
    assert pl["available"] is True and pl["n_ordered_pairs"] == 2
    assert math.isclose(pl["per_token_pp"]["fixed_pair_ci"]["point"], 3.0, abs_tol=1e-12)
    exp_pr = math.sqrt((10.0 / 14.0) * (13.0 / 15.0))
    assert math.isclose(pl["per_token_ratio_own_over_sib"]["fixed_pair_min_ci"]["point"], exp_pr, abs_tol=1e-12)
    print("SELFTEST: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        run_selftest()
        return

    C = make_boot_counts(np.random.default_rng(SEED), N_WINDOWS, B_DRAWS)

    cache_specs = [
        ("4b", "support", "mamaylm-4b.legacy32", "support", "bggpt-4b.legacy32", "ukr", "bul"),
        ("9b", "bits", "mamaylm-9b.legacy32", "bits", "bggpt-9b.legacy32", "ukr", "bul"),
        ("mistral_leolm", "support", "bielik-7b.legacy32", "support", "leolm-7b.legacy32", "pol", "deu"),
        ("mistral_occiglot", "support", "bielik-7b.legacy32", "support", "occiglot-7b.legacy32", "pol", "deu"),
        ("llama2", "support", "qra-7b.legacy32", "support", "leolm-llama2-7b.legacy32", "pol", "deu"),
    ]
    wq_specs = [
        ("4b", "wq_siblings", "mamaylm-4b.legacy32", "bggpt-4b.legacy32", "ukr", "bul", None),
        ("9b", "wq_siblings", "mamaylm-9b.legacy32", "bggpt-9b.legacy32", "ukr", "bul", None),
        ("mistral_leolm_wqsib", "wq_siblings", "bielik-7b.legacy32", "leolm-7b.legacy32", "pol", "deu", ("ces", "tur", "ukr")),
        ("mistral_leolm_da13", "wq_da13", "bielik-7b.legacy32", "leolm-7b.legacy32", "pol", "deu", ("bul", "ces", "tur", "ukr")),
        ("llama2", "wq_da13", "qra-7b.legacy32", "leolm-llama2-7b.legacy32", "pol", "deu", None),
    ]

    records: List[Dict[str, object]] = []
    for pair, ba, ma, bb, mb, lx, ly in cache_specs:
        da = load_cache_model(ba, ma)
        db = load_cache_model(bb, mb)
        for corpus in ("ntrex", "wmt24pp"):
            for L in CACHE_LEVELS:
                sch = f"u{L}"
                entry = compute_pair_entry(da, db, corpus, sch, lx, ly, C)
                records.append({
                    "pair": pair,
                    "kind": "cache",
                    "source": f"{ba}+{bb}",
                    "corpus": corpus,
                    "level": L,
                    "scheme": sch,
                    "lang_x": lx,
                    "lang_y": ly,
                    **entry,
                })

    for pair, sub, ma, mb, lx, ly, ov in wq_specs:
        da = load_wq_model(sub, ma)
        db = load_wq_model(sub, mb)
        for L in CACHE_LEVELS:
            sch = f"w{L}"
            entry = compute_pair_entry(da, db, "ntrex", sch, lx, ly, C, untaught_override=ov)
            records.append({
                "pair": pair,
                "kind": "weights",
                "source": sub,
                "corpus": "ntrex",
                "level": L,
                "scheme": sch,
                "lang_x": lx,
                "lang_y": ly,
                **entry,
            })

    out_json = {
        "data_commit": DATA_COMMIT,
        "b_draws": B_DRAWS,
        "seed": SEED,
        "n_windows": N_WINDOWS,
        "records": records,
    }
    (DIR / "flips_recount.json").write_text(json.dumps(out_json, indent=2) + "\n", encoding="utf-8")

    csv_fields = [
        "pair", "kind", "source", "corpus", "level", "scheme", "lang_x", "lang_y", "tok_equal_xy",
        "eff_tok_pp", "eff_tok_pp_lo", "eff_tok_pp_hi",
        "eff_100eng_pp", "eff_100eng_pp_lo", "eff_100eng_pp_hi",
        "ratio_own_sib", "ratio_own_sib_lo", "ratio_own_sib_hi",
        "placebo_n_langs", "placebo_tok_pair", "placebo_tok_pp", "placebo_tok_pp_lo", "placebo_tok_pp_hi",
        "placebo_tok_draw_max_lo", "placebo_tok_draw_max_hi",
        "placebo_100eng_pair", "placebo_100eng_pp", "placebo_100eng_pp_lo", "placebo_100eng_pp_hi",
        "placebo_ratio_pair", "placebo_ratio_min", "placebo_ratio_min_lo", "placebo_ratio_min_hi",
    ]
    with (DIR / "flips_recount.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_fields)
        w.writeheader()
        for r in records:
            pl = r["placebo"]
            row = {
                "pair": r["pair"], "kind": r["kind"], "source": r["source"],
                "corpus": r["corpus"], "level": r["level"], "scheme": r["scheme"],
                "lang_x": r["lang_x"], "lang_y": r["lang_y"], "tok_equal_xy": r["tok_equal_xy"],
                "eff_tok_pp": r["effect_per_token_pp"]["point"],
                "eff_tok_pp_lo": r["effect_per_token_pp"]["lo"],
                "eff_tok_pp_hi": r["effect_per_token_pp"]["hi"],
                "eff_100eng_pp": r["effect_per_100eng_pp"]["point"],
                "eff_100eng_pp_lo": r["effect_per_100eng_pp"]["lo"],
                "eff_100eng_pp_hi": r["effect_per_100eng_pp"]["hi"],
                "ratio_own_sib": r["ratio_per_token_own_over_sib"]["point"],
                "ratio_own_sib_lo": r["ratio_per_token_own_over_sib"]["lo"],
                "ratio_own_sib_hi": r["ratio_per_token_own_over_sib"]["hi"],
                "placebo_n_langs": len(pl["untaught_langs"]),
            }
            if pl["available"]:
                row.update({
                    "placebo_tok_pair": "/".join(pl["per_token_pp"]["argmax_pair"]),
                    "placebo_tok_pp": pl["per_token_pp"]["fixed_pair_ci"]["point"],
                    "placebo_tok_pp_lo": pl["per_token_pp"]["fixed_pair_ci"]["lo"],
                    "placebo_tok_pp_hi": pl["per_token_pp"]["fixed_pair_ci"]["hi"],
                    "placebo_tok_draw_max_lo": pl["per_token_pp"]["draw_max_ci"]["lo"],
                    "placebo_tok_draw_max_hi": pl["per_token_pp"]["draw_max_ci"]["hi"],
                    "placebo_100eng_pair": "/".join(pl["per_100eng_pp"]["argmax_pair"]),
                    "placebo_100eng_pp": pl["per_100eng_pp"]["fixed_pair_ci"]["point"],
                    "placebo_100eng_pp_lo": pl["per_100eng_pp"]["fixed_pair_ci"]["lo"],
                    "placebo_100eng_pp_hi": pl["per_100eng_pp"]["fixed_pair_ci"]["hi"],
                    "placebo_ratio_pair": "/".join(pl["per_token_ratio_own_over_sib"]["argmin_pair"]),
                    "placebo_ratio_min": pl["per_token_ratio_own_over_sib"]["fixed_pair_min_ci"]["point"],
                    "placebo_ratio_min_lo": pl["per_token_ratio_own_over_sib"]["fixed_pair_min_ci"]["lo"],
                    "placebo_ratio_min_hi": pl["per_token_ratio_own_over_sib"]["fixed_pair_min_ci"]["hi"],
                })
            w.writerow(row)

    print(f"WROTE {len(records)} rows to flips_recount.csv / .json")
    for r in records:
        pl = r["placebo"]
        pl_s = f"pl_tok={pl['per_token_pp']['fixed_pair_ci']['point']:+.3f}({'/'.join(pl['per_token_pp']['argmax_pair'])})" if pl["available"] else "pl=NA"
        print(
            f"  {r['pair']:19s} {r['kind']:7s} {r['corpus']:7s} L{r['level']:2d}: "
            f"tok={r['effect_per_token_pp']['point']:+.3f} [{r['effect_per_token_pp']['lo']:+.3f},{r['effect_per_token_pp']['hi']:+.3f}] "
            f"100en={r['effect_per_100eng_pp']['point']:+.3f} "
            f"R={r['ratio_per_token_own_over_sib']['point']:.3f} [{r['ratio_per_token_own_over_sib']['lo']:.3f},{r['ratio_per_token_own_over_sib']['hi']:.3f}] {pl_s}"
        )


if __name__ == "__main__":
    main()
