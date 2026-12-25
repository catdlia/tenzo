#!/usr/bin/env python3
"""Independent critic recount of D-A14 (second German adaptation: Occiglot-7B).

Written from scratch directly from PLAN.md sections 15, 18, and 19.
Reads raw CSVs and meta.json from git commit 8060052e without opening
core's bits_da14.py or D-A14 result JSON.
"""
import csv
import io
import json
import math
import pathlib
import subprocess
import numpy as np

REPO = pathlib.Path("/home/illia/CLionProjects/tenzo-agy")
REF = "8060052e"
BASE_PATH = "results/2026-12-22_support/data"
MODELS = ("mistral-7b", "bielik-7b", "leolm-7b", "occiglot-7b")
CORPORA = ("ntrex", "wmt24pp")
LANGS = ("eng", "deu", "ces", "pol", "bul", "ukr", "tur", "ell")
LEVELS = (8, 11, 16, 23, 32, 64)
LOG_LEVELS = np.log2(LEVELS)
B_DRAWS = 10000


def git_text(path: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), "show", f"{REF}:{path}"],
        capture_output=True, text=True, check=True,
    ).stdout


def load_windows_csv(model: str):
    txt = git_text(f"{BASE_PATH}/{model}.legacy32/windows.csv")
    data = {}
    for r in csv.DictReader(io.StringIO(txt)):
        if r["variant"] != "a" or r["partner"]:
            continue
        c, l, s, w = r["corpus"], r["lang"], r["scheme"], int(r["window"])
        if c not in CORPORA or l not in LANGS:
            continue
        if s != "fp" and s not in {f"u{lv}" for lv in LEVELS}:
            continue
        data.setdefault((c, l, s), {})[w] = (float(r["n"]), float(r["kl"]), float(r["nfp"]))
    out = {}
    for k, wmap in data.items():
        assert sorted(wmap) == list(range(32)), f"Missing windows for {model} {k}: {sorted(wmap)}"
        arr = np.array([wmap[w] for w in range(32)], dtype=float)
        assert np.isfinite(arr).all(), f"Non-finite values for {model} {k}"
        out[k] = arr
    return out


def load_occiglot_stage_csv(corpus: str, lang: str):
    txt = git_text(f"{BASE_PATH}/occiglot-7b.legacy32/{corpus}_{lang}.csv")
    data = {}
    for r in csv.DictReader(io.StringIO(txt)):
        s, w = r["scheme"], int(r["window"])
        if s != "fp" and s not in {f"u{lv}" for lv in LEVELS}:
            continue
        data.setdefault(s, {})[w] = (float(r["n"]), float(r["kl_sum"]), -float(r["lp_fp_sum"]))
    out = {}
    for s, wmap in data.items():
        assert sorted(wmap) == list(range(32)), f"Stage CSV missing windows {corpus}_{lang} {s}"
        arr = np.array([wmap[w] for w in range(32)], dtype=float)
        assert np.isfinite(arr).all(), f"Stage CSV non-finite {corpus}_{lang} {s}"
        out[s] = arr
    return out


def interp_crossing(x_vals: np.ndarray, y_mat: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Largest crossing where piecewise-linear curve y_mat (R, P) equals target (R,)."""
    r_cnt, p_cnt = y_mat.shape
    out = np.full(r_cnt, np.nan)
    todo = np.ones(r_cnt, dtype=bool)
    for i in range(p_cnt - 2, -1, -1):
        d0 = y_mat[:, i] - target
        d1 = y_mat[:, i + 1] - target
        hit = todo & (d0 * d1 <= 0.0) & (d0 != d1)
        out[hit] = x_vals[i] + (x_vals[i + 1] - x_vals[i]) * d0[hit] / (d0[hit] - d1[hit])
        todo &= ~hit
    for r in np.flatnonzero(todo):
        i = p_cnt - 2 if (y_mat[r] > target[r]).all() else 0
        slope = (y_mat[r, i + 1] - y_mat[r, i]) / (x_vals[i + 1] - x_vals[i])
        if slope != 0.0:
            v = x_vals[i] + (target[r] - y_mat[r, i]) / slope
            if x_vals[0] - 1.0 <= v <= x_vals[-1] + 1.0:
                out[r] = v
    return out


def ci_dict(draws: np.ndarray) -> dict:
    pt = float(draws[0])
    lo, hi = np.nanpercentile(draws[1:], [2.5, 97.5])
    return {"point": round(pt, 6), "lo": round(float(lo), 6), "hi": round(float(hi), 6)}


def delta_bits(tbl: dict, corpus: str, lang: str, weights: np.ndarray) -> np.ndarray:
    en_n = weights @ tbl[corpus, "eng", "u16"][:, 0]
    en_k = weights @ tbl[corpus, "eng", "u16"][:, 1]
    target = np.log(en_k / en_n)
    curves = np.stack([
        np.log((weights @ tbl[corpus, lang, f"u{lv}"][:, 1]) / (weights @ tbl[corpus, lang, f"u{lv}"][:, 0]))
        for lv in LEVELS
    ], axis=1)
    b = interp_crossing(LOG_LEVELS, curves, target)
    return np.clip(b - 4.0, -1.0, 2.0)


def pair_contrast(deltas: dict, pl_model: str, de_model: str):
    pl = deltas[de_model, "pol"] - deltas[pl_model, "pol"]
    de = deltas[pl_model, "deu"] - deltas[de_model, "deu"]
    return pl, de, 0.5 * (pl + de)


def verdict_m2(pl_ci, de_ci, mean_ci) -> str:
    if mean_ci["hi"] < 0.12:
        return "не повторено"
    if pl_ci["lo"] > 0.0 and de_ci["lo"] > 0.0:
        return "повторено"
    return "невизначено"


def verdict_m0(m0_ci, m2_verdict: str) -> str:
    if m0_ci["lo"] > 0.45 or m0_ci["hi"] < -0.45:
        return "сильно"
    if -0.45 < m0_ci["lo"] and m0_ci["hi"] < 0.45 and m2_verdict == "повторено":
        return "мало"
    return "невизначено"


def main():
    win = {m: load_windows_csv(m) for m in MODELS}
    meta = json.loads(git_text(f"{BASE_PATH}/occiglot-7b.legacy32/meta.json"))

    gates = {}
    max_diff = 0.0
    n_stage_files = 0
    for c in CORPORA:
        for l in LANGS:
            st = load_occiglot_stage_csv(c, l)
            n_stage_files += 1
            for s, arr in st.items():
                diff = float(np.max(np.abs(arr - win["occiglot-7b"][c, l, s])))
                if diff > max_diff:
                    max_diff = diff
    gates["gate1_stage_files_16"] = (n_stage_files == 16)
    gates["gate2_stage_matches_windows_max_abs"] = max_diff
    gates["gate2_pass"] = (max_diff <= 1e-8)

    tok_mismatches = 0
    for m in ("bielik-7b", "leolm-7b", "occiglot-7b"):
        for c in CORPORA:
            for l in LANGS:
                for s in ("fp", *(f"u{lv}" for lv in LEVELS)):
                    if not np.array_equal(win[m][c, l, s][:, 0], win["mistral-7b"][c, l, s][:, 0]):
                        tok_mismatches += 1
    gates["gate3_token_mismatches"] = tok_mismatches
    gates["gate3_pass"] = (tok_mismatches == 0)

    eager_max = max(float(meta["runs"][f"{c}_{l}"]["eager_max_abs_dlp"]) for c in CORPORA for l in LANGS)
    gates["gate4_eager_max_abs_dlp"] = eager_max
    gates["gate4_pass"] = (len(meta["runs"]) == 16 and eager_max < 1e-3)

    mono_fail = 0
    for m in MODELS:
        for c in CORPORA:
            for l in LANGS:
                ks = [float(win[m][c, l, f"u{lv}"][:, 1].sum()) for lv in LEVELS]
                if not all(ks[i] > ks[i + 1] for i in range(len(ks) - 1)):
                    mono_fail += 1
    gates["gate5_kl_monotonic_failures"] = mono_fail
    gates["gate5_pass"] = (mono_fail == 0)

    nll_de = {}
    for c in CORPORA:
        b_nll = float(win["mistral-7b"][c, "deu", "fp"][:, 2].sum() / win["mistral-7b"][c, "deu", "fp"][:, 0].sum())
        o_nll = float(win["occiglot-7b"][c, "deu", "fp"][:, 2].sum() / win["occiglot-7b"][c, "deu", "fp"][:, 0].sum())
        rel = (o_nll - b_nll) / b_nll
        nll_de[c] = {"mistral": round(b_nll, 6), "occiglot": round(o_nll, 6), "rel_change": round(rel, 6)}
    gates["gate6_de_nll_vs_base"] = nll_de
    gates["gate6_pass"] = all(v["rel_change"] < -0.001 for v in nll_de.values())

    results = {}
    for seed in (42, 0):
        rng = np.random.default_rng(seed)
        per_corpus = {}
        for c in CORPORA:
            idx = rng.integers(0, 32, (B_DRAWS, 32))
            w = np.zeros((B_DRAWS + 1, 32), dtype=float)
            w[0] = 1.0
            np.add.at(w, (np.repeat(np.arange(1, B_DRAWS + 1), 32), idx.ravel()), 1.0)

            d = {}
            for m in MODELS:
                for l in LANGS:
                    if l != "eng":
                        d[m, l] = delta_bits(win[m], c, l, w)

            m1_pl, m1_de, m1_mu = pair_contrast(d, "bielik-7b", "leolm-7b")
            m2_pl, m2_de, m2_mu = pair_contrast(d, "bielik-7b", "occiglot-7b")
            m0_mu = m2_mu - m1_mu
            m0_check = 0.5 * ((d["occiglot-7b", "pol"] - d["leolm-7b", "pol"]) + (d["leolm-7b", "deu"] - d["occiglot-7b", "deu"]))
            assert np.allclose(m0_mu, m0_check, atol=1e-12)

            m1_c = {"pl": ci_dict(m1_pl), "de": ci_dict(m1_de), "mean": ci_dict(m1_mu)}
            m2_c = {"pl": ci_dict(m2_pl), "de": ci_dict(m2_de), "mean": ci_dict(m2_mu)}
            m0_c = ci_dict(m0_mu)
            v_m2 = verdict_m2(m2_c["pl"], m2_c["de"], m2_c["mean"])
            v_m0 = verdict_m0(m0_c, v_m2)

            share_abs = abs(m0_c["point"]) / m1_c["mean"]["point"]
            inside_quarter = (max(abs(m0_c["lo"]), abs(m0_c["hi"])) < 0.25 * m1_c["mean"]["point"])

            raw_occ_minus_leo = {}
            for l in LANGS:
                o_k = win["occiglot-7b"][c, l, "u16"][:, 1].sum() / win["occiglot-7b"][c, l, "u16"][:, 0].sum()
                l_k = win["leolm-7b"][c, l, "u16"][:, 1].sum() / win["leolm-7b"][c, l, "u16"][:, 0].sum()
                raw_occ_minus_leo[l] = round(float(0.5 * math.log2(o_k / l_k)), 4)

            unt = ("ces", "bul", "ukr", "tur", "ell")
            diffs = [d["occiglot-7b", u][0] - d["bielik-7b", u][0] for u in unt]
            placebo_max = max(abs(diffs[i] - diffs[j]) / 2.0 for i in range(len(unt)) for j in range(i + 1, len(unt)))

            per_corpus[c] = {
                "M1": m1_c,
                "M2": m2_c,
                "M0": m0_c,
                "M2_verdict": v_m2,
                "M0_verdict": v_m0,
                "abs_M0_over_M1": round(float(share_abs), 4),
                "M0_ci_inside_quarter_M1": bool(inside_quarter),
                "raw_occ_minus_leo_half_log2_kl16": raw_occ_minus_leo,
                "M2_untaught_placebo_max": round(float(placebo_max), 4),
            }
        results[f"seed_{seed}"] = per_corpus

    w0 = np.ones((1, 32))
    occ_de_surcharge_diff = float(
        delta_bits(win["occiglot-7b"], "ntrex", "deu", w0)[0]
        - delta_bits(win["occiglot-7b"], "wmt24pp", "deu", w0)[0]
    )

    out = {
        "ref": REF,
        "gates": gates,
        "results": results,
        "occiglot_deu_surcharge_ntrex_minus_wmt24pp": round(occ_de_surcharge_diff, 4),
        "core_reference_from_letter": {
            "ntrex": {"M2": [0.875, 0.806, 0.952], "M0": [-0.133, -0.177, -0.087]},
            "wmt24pp": {"M2": [0.760, 0.702, 0.820], "M0": [-0.159, -0.191, -0.130]},
            "M2_verdict": "повторено",
            "M0_verdict": "мало",
        },
    }
    out_path = REPO / "results/2026-12-24_agy/critic/da14_recount.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("=== GATES ===")
    for k, v in gates.items():
        print(f"  {k}: {v}")
    print("\n=== INDEPENDENT RECOUNT (seed=42) ===")
    for c in CORPORA:
        r = results["seed_42"][c]
        fmt = lambda x: f"{x['point']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
        print(f"[{c}] M1={fmt(r['M1']['mean'])} | M2={fmt(r['M2']['mean'])} (PL {fmt(r['M2']['pl'])}, DE {fmt(r['M2']['de'])}) | M0={fmt(r['M0'])}")
        print(f"      |M0|/M1={r['abs_M0_over_M1']:.3f} | CI inside M1/4={r['M0_ci_inside_quarter_M1']} | M2={r['M2_verdict']} | M0={r['M0_verdict']} | placebo_M2={r['M2_untaught_placebo_max']:.3f}")
        print(f"      raw Occ-Leo: {r['raw_occ_minus_leo_half_log2_kl16']}")
    print(f"\nOcciglot DE surcharge NTREX - WMT24++: {occ_de_surcharge_diff:+.4f}")
    print("\n=== STABILITY (seed=0) ===")
    for c in CORPORA:
        r = results["seed_0"][c]
        fmt = lambda x: f"{x['point']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
        print(f"[{c}] M2={fmt(r['M2']['mean'])} | M0={fmt(r['M0'])} | M2={r['M2_verdict']} | M0={r['M0_verdict']}")


if __name__ == "__main__":
    main()
