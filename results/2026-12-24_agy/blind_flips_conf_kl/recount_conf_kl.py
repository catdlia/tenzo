#!/usr/bin/env python3
"""Blind independent recount of confidence adjustment (Table A) and KL in nats (Table B).

Uses only Python stdlib and numpy (zero imports from scripts/bits_* or ds).
Reads raw CSVs directly from the four pinned git commits specified in ds_core_70.txt.
Never reads PLAN.md, flips/, or ds @ e8940a00.

Usage:
    python3 recount_conf_kl.py --selftest
    python3 recount_conf_kl.py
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

REV_MAIN = "817032ca"
REV_DA20 = "63f12980"
REV_DA21 = "f3c836d6"
REV_DA16 = "4c92d71e"

LEVELS = (8, 11, 16, 23, 32, 64)
BITS = np.log2(np.asarray(LEVELS, dtype=np.float64))
N_WINDOWS = 32
B_DRAWS = 10000
SEED = 20270102

# Model data shape: {(corpus, lang, scheme): {"n": [32], "kl": [32], "p2_sum": [32] or None}}
ModelData = Dict[Tuple[str, str, str], Dict[str, Optional[np.ndarray]]]
ConstP2 = Dict[Tuple[str, str], float]


def git_show(rev: str, path: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "show", f"{rev}:{path}"],
        text=True,
    )


def git_exists(rev: str, path: str) -> bool:
    return subprocess.run(
        ["git", "-C", str(REPO_ROOT), "cat-file", "-e", f"{rev}:{path}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


def make_boot_counts(rng: np.random.Generator, n_win: int = N_WINDOWS, b_draws: int = B_DRAWS) -> np.ndarray:
    idx = rng.integers(0, n_win, size=(b_draws, n_win))
    counts = np.zeros((b_draws + 1, n_win), dtype=np.float64)
    counts[0] = 1.0
    np.add.at(counts, (np.repeat(np.arange(1, b_draws + 1), n_win), idx.ravel()), 1.0)
    return counts


def ci95(arr: np.ndarray) -> Dict[str, float]:
    pt = float(arr[0])
    reps = arr[1:]
    fin = reps[np.isfinite(reps)]
    lo, hi = np.percentile(fin, [2.5, 97.5])
    return {"point": pt, "lo": float(lo), "hi": float(hi), "n_finite": int(len(fin))}


def load_old_cache(bucket: str, mdir: str) -> Tuple[ModelData, ConstP2]:
    base = f"results/2026-12-22_{bucket}/data/{mdir}"
    raw = git_show(REV_MAIN, f"{base}/windows.csv")
    tmp: Dict[Tuple[str, str, str], Dict[int, Tuple[float, float]]] = {}
    allowed_sch = {f"u{L}" for L in LEVELS}
    for r in csv.DictReader(io.StringIO(raw)):
        if r.get("variant") != "a" or (r.get("partner") or "") != "":
            continue
        if r["corpus"] not in ("ntrex", "wmt24pp") or r["scheme"] not in allowed_sch:
            continue
        w = int(r["window"])
        n_v = float(r["n"])
        kl_v = float(r["kl"])
        if not (0 <= w < N_WINDOWS and n_v > 0 and math.isfinite(kl_v)):
            raise ValueError(f"Bad row in {base}/windows.csv: {r}")
        key = (r["corpus"], r["lang"], r["scheme"])
        bw = tmp.setdefault(key, {})
        if w in bw:
            raise ValueError(f"Dup {key} w={w} in {base}")
        bw[w] = (n_v, kl_v)
    out: ModelData = {}
    for key, wm in tmp.items():
        if len(wm) != N_WINDOWS:
            raise ValueError(f"Incomplete {key} in {base}: {len(wm)}")
        out[key] = {
            "n": np.array([wm[w][0] for w in range(N_WINDOWS)], dtype=np.float64),
            "kl": np.array([wm[w][1] for w in range(N_WINDOWS)], dtype=np.float64),
            "p2_sum": None,
        }
    p2_const: ConstP2 = {}
    ts_path = f"{base}/tokens_summary.csv"
    if git_exists(REV_MAIN, ts_path):
        for r in csv.DictReader(io.StringIO(git_show(REV_MAIN, ts_path))):
            s = (r.get("p2_mean") or "").strip()
            if s and r["corpus"] in ("ntrex", "wmt24pp"):
                val = float(s)
                k = (r["corpus"], r["lang"])
                if k in p2_const and abs(p2_const[k] - val) > 1e-8:
                    raise ValueError(f"Inconsistent p2_mean in {ts_path} {k}: {p2_const[k]} vs {val}")
                p2_const[k] = val
    return out, p2_const


def load_p2_window_csv(rev: str, path: str, prefix: str, corpus_map: Dict[str, str]) -> ModelData:
    raw = git_show(rev, path)
    allowed_sch = {f"{prefix}{L}" for L in LEVELS}
    tmp: Dict[Tuple[str, str, str], Dict[int, Tuple[float, float, float]]] = {}
    for r in csv.DictReader(io.StringIO(raw)):
        c_raw = r["corpus"]
        if c_raw not in corpus_map or r["scheme"] not in allowed_sch:
            continue
        c = corpus_map[c_raw]
        w = int(r["window"])
        n_v = float(r["n"])
        kl_v = float(r["kl_sum"])
        p2_v = float(r["p2_sum"])
        if not (0 <= w < N_WINDOWS and n_v > 0 and math.isfinite(kl_v) and math.isfinite(p2_v)):
            raise ValueError(f"Bad row in {rev}:{path}: {r}")
        key = (c, r["lang"], r["scheme"])
        bw = tmp.setdefault(key, {})
        if w in bw:
            raise ValueError(f"Dup {key} w={w} in {rev}:{path}")
        bw[w] = (n_v, kl_v, p2_v)
    out: ModelData = {}
    for key, wm in tmp.items():
        if len(wm) != N_WINDOWS:
            raise ValueError(f"Incomplete {key} in {rev}:{path}: {len(wm)}")
        out[key] = {
            "n": np.array([wm[w][0] for w in range(N_WINDOWS)], dtype=np.float64),
            "kl": np.array([wm[w][1] for w in range(N_WINDOWS)], dtype=np.float64),
            "p2_sum": np.array([wm[w][2] for w in range(N_WINDOWS)], dtype=np.float64),
        }
    return out


def load_wq_dir(subdir: str, mdir: str) -> ModelData:
    pfx = f"results/2026-12-22_support/{subdir}/{mdir}"
    files = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "ls-tree", "--name-only", REV_MAIN, f"{pfx}/"],
        text=True,
    ).splitlines()
    out: ModelData = {}
    for fp in sorted(files):
        name = fp.rsplit("/", 1)[-1]
        if not (name.startswith("ntrexwq_") and name.endswith(".csv")):
            continue
        out.update(load_p2_window_csv(REV_MAIN, fp, "w", {"ntrexwq": "ntrex"}))
    return out


def delta16_vec(
    data: ModelData,
    corpus: str,
    prefix: str,
    lang: str,
    C: np.ndarray,
    per_text: bool = False,
) -> Tuple[np.ndarray, bool, bool]:
    en_rec = data[(corpus, "eng", f"{prefix}16")]
    assert en_rec["n"] is not None and en_rec["kl"] is not None
    en_n = C @ en_rec["n"]
    en_kl = C @ en_rec["kl"]
    en_rate = en_kl / en_n
    if per_text:
        l16_n = C @ data[(corpus, lang, f"{prefix}16")]["n"]
        en_rate = en_kl / l16_n
    t = np.log(en_rate)
    ys = []
    for L in LEVELS:
        rec = data[(corpus, lang, f"{prefix}{L}")]
        ys.append(np.log((C @ rec["kl"]) / (C @ rec["n"])))
    y = np.stack(ys, axis=-1)
    above = y > t[:, None]
    last = np.where(above.any(axis=-1), len(BITS) - 1 - np.argmax(above[:, ::-1], axis=-1), -1)
    idx = np.clip(last, 0, len(BITS) - 2)
    y0 = np.take_along_axis(y, idx[:, None], axis=-1)[:, 0]
    y1 = np.take_along_axis(y, idx[:, None] + 1, axis=-1)[:, 0]
    b_cross = BITS[idx] + (t - y0) * (BITS[idx + 1] - BITS[idx]) / (y1 - y0)
    raw = b_cross - 4.0
    bad = (b_cross < BITS[0] - 1.0) | (b_cross > BITS[-1] + 1.0)
    delta = np.where(bad, np.nan, np.clip(raw, -1.0, 2.0))
    return delta, bool((last[0] < 0) or (last[0] >= len(BITS) - 1)), bool((raw[0] < -1.0) or (raw[0] > 2.0))


def half_log2_vec(
    data: ModelData,
    corpus: str,
    prefix: str,
    lang: str,
    C: np.ndarray,
    per_text: bool = False,
) -> np.ndarray:
    en_rec = data[(corpus, "eng", f"{prefix}16")]
    l_rec = data[(corpus, lang, f"{prefix}16")]
    en_kl = C @ en_rec["kl"]
    l_kl = C @ l_rec["kl"]
    if per_text:
        return 0.5 * np.log2(l_kl / en_kl)
    en_rate = en_kl / (C @ en_rec["n"])
    l_rate = l_kl / (C @ l_rec["n"])
    return 0.5 * np.log2(l_rate / en_rate)


def p2_noise_term(
    data: ModelData,
    p2_const: Optional[ConstP2],
    p2_fallback_data: Optional[ModelData],
    corpus: str,
    prefix: str,
    lang: str,
    C: np.ndarray,
) -> Tuple[Optional[np.ndarray], str]:
    rec_x = data[(corpus, lang, f"{prefix}16")]
    rec_e = data[(corpus, "eng", f"{prefix}16")]
    if rec_x["p2_sum"] is not None and rec_e["p2_sum"] is not None:
        p2_x = (C @ rec_x["p2_sum"]) / (C @ rec_x["n"])
        p2_e = (C @ rec_e["p2_sum"]) / (C @ rec_e["n"])
        return 0.5 * np.log2((1.0 - p2_x) / (1.0 - p2_e)), "per_window_p2_sum"
    if p2_fallback_data is not None:
        fx = p2_fallback_data.get((corpus, lang, "w16"))
        fe = p2_fallback_data.get((corpus, "eng", "w16"))
        if fx is not None and fe is not None and fx["p2_sum"] is not None and fe["p2_sum"] is not None:
            if not np.array_equal(fx["n"], rec_x["n"]) or not np.array_equal(fe["n"], rec_e["n"]):
                raise ValueError(f"Token count mismatch borrowing wq p2_sum for {corpus} {lang}")
            p2_x = (C @ fx["p2_sum"]) / (C @ fx["n"])
            p2_e = (C @ fe["p2_sum"]) / (C @ fe["n"])
            return 0.5 * np.log2((1.0 - p2_x) / (1.0 - p2_e)), "per_window_p2_sum_from_wq"
    if p2_const is not None and (corpus, lang) in p2_const and (corpus, "eng") in p2_const:
        val = 0.5 * math.log2((1.0 - p2_const[(corpus, lang)]) / (1.0 - p2_const[(corpus, "eng")]))
        return np.full(C.shape[0], val, dtype=np.float64), "tokens_summary_constant"
    return None, "no_data"


def eval_conf_pair(
    pair: str,
    kind: str,
    corpus: str,
    prefix: str,
    measure: str,
    per_text: bool,
    da: ModelData,
    db: ModelData,
    lx: str,
    ly: str,
    C: np.ndarray,
    p2a_const: Optional[ConstP2] = None,
    p2b_const: Optional[ConstP2] = None,
    p2a_fb: Optional[ModelData] = None,
    p2b_fb: Optional[ModelData] = None,
    note: str = "",
) -> Dict[str, object]:
    if measure == "delta16":
        ax, _, _ = delta16_vec(da, corpus, prefix, lx, C, per_text=per_text)
        bx, _, _ = delta16_vec(db, corpus, prefix, lx, C, per_text=per_text)
        ay, _, _ = delta16_vec(da, corpus, prefix, ly, C, per_text=per_text)
        by, _, _ = delta16_vec(db, corpus, prefix, ly, C, per_text=per_text)
    elif measure == "half_log2_ratio":
        ax = half_log2_vec(da, corpus, prefix, lx, C, per_text=per_text)
        bx = half_log2_vec(db, corpus, prefix, lx, C, per_text=per_text)
        ay = half_log2_vec(da, corpus, prefix, ly, C, per_text=per_text)
        by = half_log2_vec(db, corpus, prefix, ly, C, per_text=per_text)
    else:
        raise ValueError(measure)

    raw_eff = 0.5 * ((bx - ax) + (ay - by))
    n_ax, s_ax = p2_noise_term(da, p2a_const, p2a_fb, corpus, prefix, lx, C)
    n_bx, s_bx = p2_noise_term(db, p2b_const, p2b_fb, corpus, prefix, lx, C)
    n_ay, s_ay = p2_noise_term(da, p2a_const, p2a_fb, corpus, prefix, ly, C)
    n_by, s_by = p2_noise_term(db, p2b_const, p2b_fb, corpus, prefix, ly, C)
    sources = sorted({s_ax, s_bx, s_ay, s_by})
    if any(x is None for x in (n_ax, n_bx, n_ay, n_by)):
        return {
            "pair": pair, "kind": kind, "corpus": corpus, "measure": measure, "per_text": per_text,
            "lang_x": lx, "lang_y": ly,
            "raw": ci95(raw_eff),
            "adjusted": None,
            "adj_minus_raw": None,
            "p2_source": "no_data",
            "note": note,
        }
    adj_eff = 0.5 * (((bx - n_bx) - (ax - n_ax)) + ((ay - n_ay) - (by - n_by)))
    return {
        "pair": pair, "kind": kind, "corpus": corpus, "measure": measure, "per_text": per_text,
        "lang_x": lx, "lang_y": ly,
        "raw": ci95(raw_eff),
        "adjusted": ci95(adj_eff),
        "adj_minus_raw": float(adj_eff[0] - raw_eff[0]),
        "raw_x": float((bx - ax)[0]),
        "raw_y": float((ay - by)[0]),
        "adj_x": float(((bx - n_bx) - (ax - n_ax))[0]),
        "adj_y": float(((ay - n_ay) - (by - n_by))[0]),
        "p2_source": "+".join(sources),
        "note": note,
    }


def eval_conf_controlled(
    kind: str,
    corpus: str,
    prefix: str,
    uk_list: Sequence[Tuple[str, ModelData]],
    bg_list: Sequence[Tuple[str, ModelData]],
    C: np.ndarray,
) -> Dict[str, object]:
    raw_cross = []
    adj_cross = []
    for _, duk in uk_list:
        for _, dbg in bg_list:
            ax, _, _ = delta16_vec(duk, corpus, prefix, "ukr", C)
            bx, _, _ = delta16_vec(dbg, corpus, prefix, "ukr", C)
            ay, _, _ = delta16_vec(duk, corpus, prefix, "bul", C)
            by, _, _ = delta16_vec(dbg, corpus, prefix, "bul", C)
            raw_cross.append(0.5 * ((bx - ax) + (ay - by)))
            n_ax, _ = p2_noise_term(duk, None, None, corpus, prefix, "ukr", C)
            n_bx, _ = p2_noise_term(dbg, None, None, corpus, prefix, "ukr", C)
            n_ay, _ = p2_noise_term(duk, None, None, corpus, prefix, "bul", C)
            n_by, _ = p2_noise_term(dbg, None, None, corpus, prefix, "bul", C)
            assert n_ax is not None and n_bx is not None and n_ay is not None and n_by is not None
            adj_cross.append(0.5 * (((bx - n_bx) - (ax - n_ax)) + ((ay - n_ay) - (by - n_by))))
    raw_eff = np.mean(raw_cross, axis=0)
    adj_eff = np.mean(adj_cross, axis=0)
    return {
        "pair": "da16_controlled_1b", "kind": kind, "corpus": corpus, "measure": "delta16", "per_text": False,
        "lang_x": "ukr", "lang_y": "bul",
        "raw": ci95(raw_eff),
        "adjusted": ci95(adj_eff),
        "adj_minus_raw": float(adj_eff[0] - raw_eff[0]),
        "p2_source": "per_window_p2_sum",
        "note": "mean of 4 cross contrasts (UK-1/2 vs BG-1/2)",
    }


def run_selftest() -> None:
    # 1. Analytic check for confidence term sign and cancellation
    C = make_boot_counts(np.random.default_rng(7), N_WINDOWS, 50)
    def mk(n_v, kl_v, p2_v):
        return {"n": np.full(32, n_v), "kl": np.full(32, kl_v), "p2_sum": np.full(32, p2_v)}
    # A (ukr): eng kl=1, p2=0.5; ukr kl=4, p2=0.5 -> noise=0, hlog2=1.0
    # B (bul): eng kl=1, p2=0.5; ukr kl=16, p2=0.25 -> noise=0.5*log2(0.75/0.5)=0.5*log2(1.5), hlog2=2.0
    # Symmetry for bul:
    da = {("ntrex", "eng", "u16"): mk(10, 10, 5), ("ntrex", "ukr", "u16"): mk(10, 40, 5), ("ntrex", "bul", "u16"): mk(10, 160, 2.5)}
    db = {("ntrex", "eng", "u16"): mk(10, 10, 5), ("ntrex", "ukr", "u16"): mk(10, 160, 2.5), ("ntrex", "bul", "u16"): mk(10, 40, 5)}
    r = eval_conf_pair("syn", "cache", "ntrex", "u", "half_log2_ratio", False, da, db, "ukr", "bul", C)
    exp_raw = 1.0
    exp_adj = 1.0 - 0.5 * math.log2(1.5)
    assert math.isclose(r["raw"]["point"], exp_raw, abs_tol=1e-12)
    assert math.isclose(r["adjusted"]["point"], exp_adj, abs_tol=1e-12)

    # 2. Verify all 3 mandatory controls from ds_core_70.txt line 13!
    m4a, p4a = load_old_cache("support", "mamaylm-4b.legacy32")
    m4b, p4b = load_old_cache("support", "bggpt-4b.legacy32")
    m9a, p9a = load_old_cache("bits", "mamaylm-9b.legacy32")
    m9b, p9b = load_old_cache("bits", "bggpt-9b.legacy32")
    m7a, p7a = load_old_cache("support", "bielik-7b.legacy32")
    m7b, p7b = load_old_cache("support", "leolm-7b.legacy32")
    C1 = make_boot_counts(np.random.default_rng(1), N_WINDOWS, 10)
    r4 = eval_conf_pair("4b", "cache", "ntrex", "u", "delta16", False, m4a, m4b, "ukr", "bul", C1, p4a, p4b)["adjusted"]["point"]
    r9 = eval_conf_pair("9b", "cache", "ntrex", "u", "delta16", False, m9a, m9b, "ukr", "bul", C1, p9a, p9b)["adjusted"]["point"]
    r7 = eval_conf_pair("mistral_leolm", "cache", "ntrex", "u", "delta16", False, m7a, m7b, "pol", "deu", C1, p7a, p7b)["adjusted"]["point"]
    print(f"CONTROLS: 4B={r4:.6f} (exp 0.147), 9B={r9:.6f} (exp 0.375), Mistral-7B={r7:.6f} (exp 0.773)")
    assert abs(r4 - 0.147) < 0.001, f"4B control mismatch: {r4}"
    assert abs(r9 - 0.375) < 0.001, f"9B control mismatch: {r9}"
    assert abs(r7 - 0.773) < 0.001, f"Mistral-7B control mismatch: {r7}"
    print("SELFTEST: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        run_selftest()
        return

    C = make_boot_counts(np.random.default_rng(SEED), N_WINDOWS, B_DRAWS)

    # Load all datasets from the 4 pinned commits
    c4a, p4a = load_old_cache("support", "mamaylm-4b.legacy32")
    c4b, p4b = load_old_cache("support", "bggpt-4b.legacy32")
    c4_it, p4_it = load_old_cache("support", "gemma-3-4b-it.legacy32")
    c4_pt, p4_pt = load_old_cache("bits", "gemma-3-4b-pt.legacy32")

    c9a, p9a = load_old_cache("bits", "mamaylm-9b.legacy32")
    c9b, p9b = load_old_cache("bits", "bggpt-9b.legacy32")
    c9_base, p9_base = load_old_cache("bits", "gemma-2-9b-it.legacy32")

    c7a, p7a = load_old_cache("support", "bielik-7b.legacy32")
    c7b, p7b = load_old_cache("support", "leolm-7b.legacy32")
    c7_occ, p7_occ = load_old_cache("support", "occiglot-7b.legacy32")
    c7_base, p7_base = load_old_cache("support", "mistral-7b.legacy32")

    cl2a, pl2a = load_old_cache("support", "qra-7b.legacy32")
    cl2b, pl2b = load_old_cache("support", "leolm-llama2-7b.legacy32")
    cl2_base, pl2_base = load_old_cache("support", "llama-2-7b.legacy32")

    w4a = load_wq_dir("wq_siblings", "mamaylm-4b.legacy32")
    w4b = load_wq_dir("wq_siblings", "bggpt-4b.legacy32")
    w9a = load_wq_dir("wq_siblings", "mamaylm-9b.legacy32")
    w9b = load_wq_dir("wq_siblings", "bggpt-9b.legacy32")
    w9_base = load_wq_dir("wq_siblings", "gemma-2-9b-it.legacy32")
    w7a = load_wq_dir("wq_da13", "bielik-7b.legacy32")
    w7b = load_wq_dir("wq_da13", "leolm-7b.legacy32")
    w7_base = load_wq_dir("wq_siblings", "mistral-7b.legacy32")
    wl2a = load_wq_dir("wq_da13", "qra-7b.legacy32")
    wl2b = load_wq_dir("wq_da13", "leolm-llama2-7b.legacy32")

    da20_base = load_p2_window_csv(REV_DA20, "results/2026-12-24_agy/da20/llama-3.1-8b/windows.csv", "u", {"ntrex": "ntrex", "wmt24pp": "wmt24pp"})
    da20_pl = load_p2_window_csv(REV_DA20, "results/2026-12-24_agy/da20/pllum-8b/windows.csv", "u", {"ntrex": "ntrex", "wmt24pp": "wmt24pp"})
    da20_kr = load_p2_window_csv(REV_DA20, "results/2026-12-24_agy/da20/krikri-8b/windows.csv", "u", {"ntrex": "ntrex", "wmt24pp": "wmt24pp"})

    da21_base = load_p2_window_csv(REV_DA21, "results/2026-12-24_agy/da21/qwen3-8b/windows.csv", "u", {"ntrex": "ntrex", "wmt24pp": "wmt24pp"})
    da21_de = load_p2_window_csv(REV_DA21, "results/2026-12-24_agy/da21/qwen3-8b-de/windows.csv", "u", {"ntrex": "ntrex", "wmt24pp": "wmt24pp"})
    da21_fr = load_p2_window_csv(REV_DA21, "results/2026-12-24_agy/da21/qwen3-8b-fr/windows.csv", "u", {"ntrex": "ntrex", "wmt24pp": "wmt24pp"})

    def load_da16(name: str, wq: bool = False) -> ModelData:
        sfx = "_wq" if wq else ""
        pref = "w" if wq else "u"
        cmap = {"ntrexwq": "ntrex"} if wq else {"ntrex": "ntrex", "wmt24pp": "wmt24pp"}
        return load_p2_window_csv(REV_DA16, f"results/2026-12-22_req/core_da16/measure/main/{name}{sfx}/windows.csv", pref, cmap)

    d16_base, d16_uk1, d16_uk2, d16_bg1, d16_bg2 = [load_da16(x, False) for x in ("base", "UK-1", "UK-2", "BG-1", "BG-2")]
    d16w_base, d16w_uk1, d16w_uk2, d16w_bg1, d16w_bg2 = [load_da16(x, True) for x in ("base", "UK-1", "UK-2", "BG-1", "BG-2")]

    # ---------------- Table A: Confidence adjustment ----------------
    table_a: List[Dict[str, object]] = [
        eval_conf_pair("4b", "cache", "ntrex", "u", "delta16", False, c4a, c4b, "ukr", "bul", C, p4a, p4b, note="old cache p2_mean constant"),
        eval_conf_pair("4b", "cache", "wmt24pp", "u", "delta16", False, c4a, c4b, "ukr", "bul", C, p4a, p4b, note="old cache p2_mean constant"),
        eval_conf_pair("4b", "weights", "ntrex", "w", "delta16", False, w4a, w4b, "ukr", "bul", C),

        eval_conf_pair("9b", "cache", "ntrex", "u", "delta16", False, c9a, c9b, "ukr", "bul", C, p9a, p9b, note="old cache p2_mean constant"),
        eval_conf_pair("9b", "cache", "wmt24pp", "u", "delta16", False, c9a, c9b, "ukr", "bul", C, p9a, p9b, note="old cache p2_mean constant"),
        eval_conf_pair("9b", "weights", "ntrex", "w", "delta16", False, w9a, w9b, "ukr", "bul", C),

        eval_conf_pair("mistral_leolm", "cache", "ntrex", "u", "delta16", False, c7a, c7b, "pol", "deu", C, p7a, p7b, note="old cache p2_mean constant"),
        eval_conf_pair("mistral_leolm", "cache", "wmt24pp", "u", "delta16", False, c7a, c7b, "pol", "deu", C, p7a, p7b, note="old cache p2_mean constant"),
        eval_conf_pair("mistral_leolm", "weights", "ntrex", "w", "delta16", False, w7a, w7b, "pol", "deu", C),

        eval_conf_pair("mistral_occiglot", "cache", "ntrex", "u", "delta16", False, c7a, c7_occ, "pol", "deu", C, p7a, p7_occ, note="occiglot p2 missing"),
        eval_conf_pair("mistral_occiglot", "cache", "wmt24pp", "u", "delta16", False, c7a, c7_occ, "pol", "deu", C, p7a, p7_occ, note="occiglot p2 missing"),

        eval_conf_pair("llama2", "cache", "ntrex", "u", "delta16", False, cl2a, cl2b, "pol", "deu", C, pl2a, pl2b, wl2a, wl2b, note="p2_sum from wq_da13"),
        eval_conf_pair("llama2", "cache", "wmt24pp", "u", "delta16", False, cl2a, cl2b, "pol", "deu", C, pl2a, pl2b, note="no p2 for wmt24pp"),
        eval_conf_pair("llama2", "weights", "ntrex", "w", "delta16", False, wl2a, wl2b, "pol", "deu", C),

        eval_conf_pair("da20_pllum_krikri", "cache", "ntrex", "u", "half_log2_ratio", False, da20_pl, da20_kr, "pol", "ell", C, note="Krikri extended vocab: p2 per token not directly comparable"),
        eval_conf_pair("da20_pllum_krikri", "cache", "wmt24pp", "u", "half_log2_ratio", False, da20_pl, da20_kr, "pol", "ell", C, note="Krikri extended vocab: p2 per token not directly comparable"),
        eval_conf_pair("da20_pllum_krikri_sametext", "cache", "ntrex", "u", "half_log2_ratio", True, da20_pl, da20_kr, "pol", "ell", C, note="same-text measure; Krikri extended vocab: p2 per token not directly comparable"),
        eval_conf_pair("da20_pllum_krikri_sametext", "cache", "wmt24pp", "u", "half_log2_ratio", True, da20_pl, da20_kr, "pol", "ell", C, note="same-text measure; Krikri extended vocab: p2 per token not directly comparable"),

        eval_conf_pair("da21_qwen3_cot_sft", "cache", "ntrex", "u", "half_log2_ratio", False, da21_de, da21_fr, "deu", "fra", C, note="CoT-SFT (separate from CPT pairs)"),
        eval_conf_pair("da21_qwen3_cot_sft", "cache", "wmt24pp", "u", "half_log2_ratio", False, da21_de, da21_fr, "deu", "fra", C, note="CoT-SFT (separate from CPT pairs)"),

        eval_conf_controlled("cache", "ntrex", "u", [("UK-1", d16_uk1), ("UK-2", d16_uk2)], [("BG-1", d16_bg1), ("BG-2", d16_bg2)], C),
        eval_conf_controlled("cache", "wmt24pp", "u", [("UK-1", d16_uk1), ("UK-2", d16_uk2)], [("BG-1", d16_bg1), ("BG-2", d16_bg2)], C),
        eval_conf_controlled("weights", "ntrex", "w", [("UK-1", d16w_uk1), ("UK-2", d16w_uk2)], [("BG-1", d16w_bg1), ("BG-2", d16w_bg2)], C),
    ]

    # Mandatory controls check
    ctrl_lookup = {(r["pair"], r["kind"], r["corpus"]): r["adjusted"]["point"] for r in table_a if r["adjusted"] is not None}
    c4_pt_val = ctrl_lookup[("4b", "cache", "ntrex")]
    c9_pt_val = ctrl_lookup[("9b", "cache", "ntrex")]
    c7_pt_val = ctrl_lookup[("mistral_leolm", "cache", "ntrex")]
    assert abs(c4_pt_val - 0.147) < 0.001, f"4B control failed: {c4_pt_val}"
    assert abs(c9_pt_val - 0.375) < 0.001, f"9B control failed: {c9_pt_val}"
    assert abs(c7_pt_val - 0.773) < 0.001, f"Mistral-7B control failed: {c7_pt_val}"

    # ---------------- Table B: KL in nats (4-bit L=16, 3-bit L=8) ----------------
    table_b: List[Dict[str, object]] = []

    def add_kl_group(pair: str, kind: str, corpus: str, prefix: str, models: Sequence[Tuple[str, str, ModelData]], langs: Sequence[str]) -> None:
        for role, mname, mdata in models:
            for L in (16, 8):
                sch = f"{prefix}{L}"
                en_rec = mdata[(corpus, "eng", sch)]
                n_eng_sum = float(en_rec["n"].sum())
                for lang in langs:
                    rec = mdata[(corpus, lang, sch)]
                    n_sum = float(rec["n"].sum())
                    kl_sum = float(rec["kl"].sum())
                    table_b.append({
                        "pair": pair,
                        "kind": kind,
                        "corpus": corpus,
                        "role": role,
                        "model": mname,
                        "bits_nominal": 4 if L == 16 else 3,
                        "level": L,
                        "scheme": sch,
                        "lang": lang,
                        "n_windows": N_WINDOWS,
                        "n_tokens_sum": int(round(n_sum)),
                        "n_eng_sum": int(round(n_eng_sum)),
                        "kl_sum_total": kl_sum,
                        "kl_per_token_nats": kl_sum / n_sum,
                        "kl_per_100_en_tokens_nats": 100.0 * kl_sum / n_eng_sum,
                    })

    for corp in ("ntrex", "wmt24pp"):
        m4 = [("sib_x", "mamaylm-4b", c4a), ("sib_y", "bggpt-4b", c4b), ("base_it", "gemma-3-4b-it", c4_it)]
        if corp == "ntrex":
            m4.append(("base_pt", "gemma-3-4b-pt", c4_pt))
        add_kl_group("4b", "cache", corp, "u", m4, ("ukr", "bul", "eng"))
        add_kl_group("9b", "cache", corp, "u", [("sib_x", "mamaylm-9b", c9a), ("sib_y", "bggpt-9b", c9b), ("base_it", "gemma-2-9b-it", c9_base)], ("ukr", "bul", "eng"))
        add_kl_group("mistral_leolm", "cache", corp, "u", [("sib_x", "bielik-7b", c7a), ("sib_y", "leolm-7b", c7b), ("base", "mistral-7b", c7_base)], ("pol", "deu", "eng"))
        add_kl_group("mistral_occiglot", "cache", corp, "u", [("sib_x", "bielik-7b", c7a), ("sib_y", "occiglot-7b", c7_occ), ("base", "mistral-7b", c7_base)], ("pol", "deu", "eng"))
        add_kl_group("llama2", "cache", corp, "u", [("sib_x", "qra-7b", cl2a), ("sib_y", "leolm-llama2-7b", cl2b), ("base", "llama-2-7b", cl2_base)], ("pol", "deu", "eng"))
        add_kl_group("da20_pllum_krikri", "cache", corp, "u", [("sib_x", "pllum-8b", da20_pl), ("sib_y", "krikri-8b", da20_kr), ("base", "llama-3.1-8b", da20_base)], ("pol", "ell", "eng"))
        add_kl_group("da21_qwen3_cot_sft", "cache", corp, "u", [("sib_x", "qwen3-8b-de", da21_de), ("sib_y", "qwen3-8b-fr", da21_fr), ("base", "qwen3-8b", da21_base)], ("deu", "fra", "eng"))
        add_kl_group("da16_controlled_1b", "cache", corp, "u", [("uk1", "UK-1", d16_uk1), ("uk2", "UK-2", d16_uk2), ("bg1", "BG-1", d16_bg1), ("bg2", "BG-2", d16_bg2), ("base", "llama-3.2-1b", d16_base)], ("ukr", "bul", "eng"))

    add_kl_group("4b", "weights", "ntrex", "w", [("sib_x", "mamaylm-4b", w4a), ("sib_y", "bggpt-4b", w4b)], ("ukr", "bul", "eng"))
    add_kl_group("9b", "weights", "ntrex", "w", [("sib_x", "mamaylm-9b", w9a), ("sib_y", "bggpt-9b", w9b), ("base_it", "gemma-2-9b-it", w9_base)], ("ukr", "bul", "eng"))
    add_kl_group("mistral_leolm", "weights", "ntrex", "w", [("sib_x", "bielik-7b", w7a), ("sib_y", "leolm-7b", w7b), ("base", "mistral-7b", w7_base)], ("pol", "deu", "eng"))
    add_kl_group("llama2", "weights", "ntrex", "w", [("sib_x", "qra-7b", wl2a), ("sib_y", "leolm-llama2-7b", wl2b)], ("pol", "deu", "eng"))
    add_kl_group("da16_controlled_1b", "weights", "ntrex", "w", [("uk1", "UK-1", d16w_uk1), ("uk2", "UK-2", d16w_uk2), ("bg1", "BG-1", d16w_bg1), ("bg2", "BG-2", d16w_bg2), ("base", "llama-3.2-1b", d16w_base)], ("ukr", "bul", "eng"))

    # Write outputs
    payload = {
        "sources": {"main": REV_MAIN, "da20": REV_DA20, "da21": REV_DA21, "da16": REV_DA16},
        "b_draws": B_DRAWS,
        "seed": SEED,
        "controls": {
            "4b_ntrex_cache_adj": c4_pt_val,
            "9b_ntrex_cache_adj": c9_pt_val,
            "mistral_leolm_ntrex_cache_adj": c7_pt_val,
            "all_ok": True,
        },
        "missing_base_weights_notes": ["4b weights base missing", "llama2 weights base missing", "mistral_occiglot weights missing"],
        "table_a": table_a,
        "table_b": table_b,
    }
    (DIR / "conf_kl_recount.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    with (DIR / "table_a_conf_recount.csv").open("w", encoding="utf-8", newline="") as f:
        fields = [
            "pair", "kind", "corpus", "measure", "per_text", "lang_x", "lang_y",
            "raw_pt", "raw_lo", "raw_hi",
            "adj_pt", "adj_lo", "adj_hi", "adj_minus_raw",
            "p2_source", "note",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in table_a:
            adj = r["adjusted"]
            w.writerow({
                "pair": r["pair"], "kind": r["kind"], "corpus": r["corpus"],
                "measure": r["measure"], "per_text": r["per_text"],
                "lang_x": r["lang_x"], "lang_y": r["lang_y"],
                "raw_pt": r["raw"]["point"], "raw_lo": r["raw"]["lo"], "raw_hi": r["raw"]["hi"],
                "adj_pt": "" if adj is None else adj["point"],
                "adj_lo": "" if adj is None else adj["lo"],
                "adj_hi": "" if adj is None else adj["hi"],
                "adj_minus_raw": "" if r["adj_minus_raw"] is None else r["adj_minus_raw"],
                "p2_source": r["p2_source"], "note": r["note"],
            })

    with (DIR / "table_b_kl_nats_recount.csv").open("w", encoding="utf-8", newline="") as f:
        fields = list(table_b[0].keys())
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in table_b:
            w.writerow(r)

    print(f"CONTROLS OK: 4B={c4_pt_val:.6f}, 9B={c9_pt_val:.6f}, Mistral-7B={c7_pt_val:.6f}")
    print(f"WROTE table_a ({len(table_a)} rows), table_b ({len(table_b)} rows)")
    for r in table_a:
        adj_s = f"{r['adjusted']['point']:+.3f} [{r['adjusted']['lo']:+.3f},{r['adjusted']['hi']:+.3f}]" if r["adjusted"] else "no_data"
        print(f"  A {r['pair']:27s} {r['kind']:7s} {r['corpus']:7s} {r['measure']:15s}: raw={r['raw']['point']:+.3f} [{r['raw']['lo']:+.3f},{r['raw']['hi']:+.3f}] -> adj={adj_s} ({r['p2_source']})")


if __name__ == "__main__":
    main()
