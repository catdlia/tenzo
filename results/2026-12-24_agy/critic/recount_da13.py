#!/usr/bin/env python3
"""Independent critic recount of D-A13 (4th sibling base Llama-2-7B + 3rd lang BG on Mistral-7B).

Written from scratch directly from PLAN.md sections 15 and 17 (including 24.12 14:01 amendments).
Reads raw windows.csv and wq_da13/*.csv from commit 27755b7f without opening
core's bits_da13.py or D-A13 result JSON.
"""
import csv
import io
import json
import math
import pathlib
import subprocess
import numpy as np

REPO = pathlib.Path("/home/illia/CLionProjects/tenzo-agy")
REF = "27755b7f"
SUP = "results/2026-12-22_support"
LEVELS = (8, 11, 16, 23, 32, 64)
LOG_LV = np.log2(LEVELS)
B_DRAWS = 10000


def git_text(path: str) -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), "show", f"{REF}:{path}"],
        capture_output=True, text=True, check=True,
    ).stdout


def load_cache(model: str, corpora_langs: dict):
    txt = git_text(f"{SUP}/data/{model}.legacy32/windows.csv")
    data = {}
    for r in csv.DictReader(io.StringIO(txt)):
        if r["variant"] != "a" or r["partner"]:
            continue
        c, l, s, w = r["corpus"], r["lang"], r["scheme"], int(r["window"])
        if c not in corpora_langs or l not in corpora_langs[c]:
            continue
        if s != "fp" and s not in {f"u{lv}" for lv in LEVELS}:
            continue
        data.setdefault((c, l, s), {})[w] = (float(r["n"]), float(r["kl"]), float(r["nfp"]))
    out = {}
    for c, langs in corpora_langs.items():
        for l in langs:
            for s in ("fp", *(f"u{lv}" for lv in LEVELS)):
                k = (c, l, s)
                assert k in data and sorted(data[k]) == list(range(32)), f"Missing {model} {k}"
                arr = np.array([data[k][w] for w in range(32)], dtype=float)
                assert np.isfinite(arr).all(), f"Non-finite {model} {k}"
                out[k] = arr
    return out


def load_weights(model: str, langs: tuple):
    out = {}
    for l in langs:
        txt = git_text(f"{SUP}/wq_da13/{model}.legacy32/ntrexwq_{l}.csv")
        data = {}
        for r in csv.DictReader(io.StringIO(txt)):
            s, w = r["scheme"], int(r["window"])
            if s not in {f"w{lv}" for lv in LEVELS}:
                continue
            data.setdefault(s, {})[w] = (float(r["n"]), float(r["kl_sum"]), -float(r["lp_fp_sum"]))
        for s in (f"w{lv}" for lv in LEVELS):
            assert s in data and sorted(data[s]) == list(range(32)), f"Missing wq {model} {l} {s}"
            arr = np.array([data[s][w] for w in range(32)], dtype=float)
            assert np.isfinite(arr).all(), f"Non-finite wq {model} {l} {s}"
            out[("ntrex", l, s)] = arr
    return out


def interp_crossing(x_vals: np.ndarray, y_mat: np.ndarray, target: np.ndarray) -> np.ndarray:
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


def delta_bits(tbl: dict, corpus: str, lang: str, weights: np.ndarray, prefix: str = "u", same_text: bool = False) -> np.ndarray:
    en_k = weights @ tbl[corpus, "eng", f"{prefix}16"][:, 1]
    en_n = 1.0 if same_text else (weights @ tbl[corpus, "eng", f"{prefix}16"][:, 0])
    target = np.log(en_k / en_n)
    curves = np.stack([
        np.log((weights @ tbl[corpus, lang, f"{prefix}{lv}"][:, 1]) / (1.0 if same_text else (weights @ tbl[corpus, lang, f"{prefix}{lv}"][:, 0])))
        for lv in LEVELS
    ], axis=1)
    return np.clip(interp_crossing(LOG_LV, curves, target) - 4.0, -1.0, 2.0)


def ci(draws: np.ndarray) -> dict:
    lo, hi = np.nanpercentile(draws[1:], [2.5, 97.5])
    return {"point": round(float(draws[0]), 6), "lo": round(float(lo), 6), "hi": round(float(hi), 6)}


def raw_half_log2_ratio(tbl_a: dict, tbl_b: dict, corpus: str, lang: str, weights: np.ndarray, prefix: str = "u") -> np.ndarray:
    """Positive means `lang` is cheaper in A than in B (B KL > A KL)."""
    ka = (weights @ tbl_a[corpus, lang, f"{prefix}16"][:, 1]) / (weights @ tbl_a[corpus, lang, f"{prefix}16"][:, 0])
    kb = (weights @ tbl_b[corpus, lang, f"{prefix}16"][:, 1]) / (weights @ tbl_b[corpus, lang, f"{prefix}16"][:, 0])
    return 0.5 * np.log2(kb / ka)


def verdict_pair(a_ci: dict, b_ci: dict, m_ci: dict) -> str:
    if m_ci["hi"] < 0.12:
        return "не повторено"
    if a_ci["lo"] > 0.0 and b_ci["lo"] > 0.0:
        return "повторено"
    return "невизначено"


def make_weights(seed: int, n_win: int = 32, b_draws: int = B_DRAWS) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_win, (b_draws, n_win))
    w = np.zeros((b_draws + 1, n_win), dtype=float)
    w[0] = 1.0
    np.add.at(w, (np.repeat(np.arange(1, b_draws + 1), n_win), idx.ravel()), 1.0)
    return w


def main():
    ll_spec = {"ntrex": ("eng", "deu", "ces", "pol", "bul", "ukr", "tur", "ell"), "wmt24pp": ("eng", "pol", "deu")}
    bg_spec = {"ntrex": ("eng", "bul", "pol", "deu", "ukr", "tur"), "wmt24pp": ("eng", "bul", "pol", "deu")}
    mi_spec = {"ntrex": ("eng", "deu", "ces", "pol", "bul", "ukr", "tur", "ell"), "wmt24pp": ("eng", "bul", "pol", "deu")}

    c_llama = {m: load_cache(m, ll_spec) for m in ("llama-2-7b", "qra-7b", "leolm-llama2-7b")}
    c_bggpt = load_cache("bggpt-7b", bg_spec)
    c_bielik = load_cache("bielik-7b", mi_spec)
    c_leolm = load_cache("leolm-7b", mi_spec)

    w_qra = load_weights("qra-7b", ("eng", "pol", "deu", "ukr"))
    w_leol2 = load_weights("leolm-llama2-7b", ("eng", "pol", "deu", "ukr"))
    w_bggpt = load_weights("bggpt-7b", ("eng", "bul", "pol", "deu"))
    w_bielik = load_weights("bielik-7b", ("eng", "bul", "pol", "deu", "ces", "tur", "ukr"))
    w_leolm = load_weights("leolm-7b", ("eng", "bul", "pol", "deu", "ces", "tur", "ukr"))

    # --- Gates ---
    gates = {}
    # 1. Llama-2 token identity across llama-2-7b, qra-7b, leolm-llama2-7b
    tok_ll = 0
    for m in ("qra-7b", "leolm-llama2-7b"):
        for c, ls in ll_spec.items():
            for l in ls:
                for s in ("fp", *(f"u{lv}" for lv in LEVELS)):
                    if not np.array_equal(c_llama[m][c, l, s][:, 0], c_llama["llama-2-7b"][c, l, s][:, 0]):
                        tok_ll += 1
    gates["llama2_token_mismatches"] = tok_ll

    # 2. Mistral-7B BgGPT token identity for eng, pol, deu (note: 1 tok diff allowed in deu per plan)
    tok_bg = {}
    for l in ("eng", "pol", "deu", "bul"):
        for c in ("ntrex", "wmt24pp"):
            diff = int(np.sum(np.abs(c_bggpt[c, l, "fp"][:, 0] - c_bielik[c, l, "fp"][:, 0])))
            tok_bg[f"{c}_{l}"] = diff
    gates["bggpt_vs_bielik_token_abs_diff_sum"] = tok_bg

    # 3. KL monotonic decrease with L
    mono_fail = 0
    for name, tbl, spec, pref in [
        ("llama-2-7b", c_llama["llama-2-7b"], ll_spec, "u"),
        ("qra-7b", c_llama["qra-7b"], ll_spec, "u"),
        ("leolm-llama2-7b", c_llama["leolm-llama2-7b"], ll_spec, "u"),
        ("bggpt-7b", c_bggpt, bg_spec, "u"),
        ("bielik-7b", c_bielik, mi_spec, "u"),
        ("leolm-7b", c_leolm, mi_spec, "u"),
        ("w_qra", w_qra, {"ntrex": ("eng", "pol", "deu", "ukr")}, "w"),
        ("w_leol2", w_leol2, {"ntrex": ("eng", "pol", "deu", "ukr")}, "w"),
        ("w_bggpt", w_bggpt, {"ntrex": ("eng", "bul", "pol", "deu")}, "w"),
        ("w_bielik", w_bielik, {"ntrex": ("eng", "bul", "pol", "deu")}, "w"),
        ("w_leolm", w_leolm, {"ntrex": ("eng", "bul", "pol", "deu")}, "w"),
    ]:
        for c, ls in spec.items():
            for l in ls:
                ks = [float(tbl[c, l, f"{pref}{lv}"][:, 1].sum()) for lv in LEVELS]
                if not all(ks[i] > ks[i + 1] for i in range(len(ks) - 1)):
                    mono_fail += 1
                    print("MONO FAIL:", name, c, l, ks)
    gates["kl_monotonic_failures"] = mono_fail

    # 4. WMT24++ trained-language NLL lower than base (Llama-2)
    nll_checks = {}
    for m, lang in (("qra-7b", "pol"), ("leolm-llama2-7b", "deu")):
        for c in ("ntrex", "wmt24pp"):
            b = c_llama["llama-2-7b"][c, lang, "fp"][:, 2].sum() / c_llama["llama-2-7b"][c, lang, "fp"][:, 0].sum()
            q = c_llama[m][c, lang, "fp"][:, 2].sum() / c_llama[m][c, lang, "fp"][:, 0].sum()
            nll_checks[f"{m}_{c}_{lang}"] = {"base": round(float(b), 5), "model": round(float(q), 5), "rel": round(float((q - b) / b), 5)}
    gates["llama2_nll_vs_base"] = nll_checks

    # 5. Weights fp NLL == cache fp NLL check
    w_nll_max_diff = 0.0
    for name, wt, ct, ls in [
        ("qra-7b", w_qra, c_llama["qra-7b"], ("eng", "pol", "deu", "ukr")),
        ("leolm-llama2-7b", w_leol2, c_llama["leolm-llama2-7b"], ("eng", "pol", "deu", "ukr")),
        ("bggpt-7b", w_bggpt, c_bggpt, ("eng", "bul", "pol", "deu")),
        ("bielik-7b", w_bielik, c_bielik, ("eng", "bul", "pol", "deu")),
        ("leolm-7b", w_leolm, c_leolm, ("eng", "bul", "pol", "deu")),
    ]:
        for l in ls:
            d_n = abs(wt["ntrex", l, "w16"][:, 2].sum() - ct["ntrex", l, "fp"][:, 2].sum()) / ct["ntrex", l, "fp"][:, 2].sum()
            w_nll_max_diff = max(w_nll_max_diff, float(d_n))
    gates["weights_vs_cache_fp_nll_max_rel_diff"] = w_nll_max_diff

    # --- Main calculations across seed 42 (plus sensitivity seeds 0, 123, 2026 for Llama-2 NTREX PL) ---
    w = make_weights(42)

    def eval_pair(ta, tb, corpus, la, lb, pref="u", same_text=False, weights=w):
        da_la = delta_bits(ta, corpus, la, weights, pref, same_text)
        db_la = delta_bits(tb, corpus, la, weights, pref, same_text)
        da_lb = delta_bits(ta, corpus, lb, weights, pref, same_text)
        db_lb = delta_bits(tb, corpus, lb, weights, pref, same_text)
        a_eff = db_la - da_la
        b_eff = da_lb - db_lb
        mean_eff = 0.5 * (a_eff + b_eff)
        ac, bc, mc = ci(a_eff), ci(b_eff), ci(mean_eff)
        # Anchor-free (half log2 KL16/n)
        ra = ci(raw_half_log2_ratio(ta, tb, corpus, la, weights, pref))
        rb = ci(raw_half_log2_ratio(tb, ta, corpus, lb, weights, pref))
        rm = ci(0.5 * (raw_half_log2_ratio(ta, tb, corpus, la, weights, pref) + raw_half_log2_ratio(tb, ta, corpus, lb, weights, pref)))
        return {
            "langs": [la, lb],
            "same_text": same_text,
            la: ac, lb: bc, "mean": mc,
            "verdict": verdict_pair(ac, bc, mc),
            "raw_no_anchor": {la: ra, lb: rb, "mean": rm},
        }

    out = {"ref": REF, "gates": gates, "seed": 42}

    # Llama-2 pair (Qra-7b PL / LeoLM-Llama2 DE)
    llama = {}
    for c in ("ntrex", "wmt24pp"):
        p = eval_pair(c_llama["qra-7b"], c_llama["leolm-llama2-7b"], c, "pol", "deu", "u", False)
        # vs base (PLAN §17)
        d_b_pl = delta_bits(c_llama["llama-2-7b"], c, "pol", w, "u", False)
        d_q_pl = delta_bits(c_llama["qra-7b"], c, "pol", w, "u", False)
        d_b_de = delta_bits(c_llama["llama-2-7b"], c, "deu", w, "u", False)
        d_l_de = delta_bits(c_llama["leolm-llama2-7b"], c, "deu", w, "u", False)
        p["vs_base_pl_drop"] = ci(d_b_pl - d_q_pl)
        p["vs_base_de_drop"] = ci(d_b_de - d_l_de)
        # raw who pays
        own_fall = 0.5 * (raw_half_log2_ratio(c_llama["qra-7b"], c_llama["llama-2-7b"], c, "pol", w, "u")
                        + raw_half_log2_ratio(c_llama["leolm-llama2-7b"], c_llama["llama-2-7b"], c, "deu", w, "u"))
        sib_rise = 0.5 * (raw_half_log2_ratio(c_llama["llama-2-7b"], c_llama["leolm-llama2-7b"], c, "pol", w, "u")
                        + raw_half_log2_ratio(c_llama["llama-2-7b"], c_llama["qra-7b"], c, "deu", w, "u"))
        p["who_pays_raw"] = {"own_fall": ci(own_fall), "sib_rise": ci(sib_rise), "sib_minus_own": ci(sib_rise - own_fall)}
        llama[c] = p
    llama["weights_ntrex"] = eval_pair(w_qra, w_leol2, "ntrex", "pol", "deu", "w", False)
    out["llama2"] = llama

    # Multi-seed + 100k bootstrap check specifically on Llama-2 NTREX PL lower bound!
    pl_seeds = {}
    for sd in (0, 1, 42, 123, 2026):
        ws = make_weights(sd, 32, 10000)
        eff = delta_bits(c_llama["leolm-llama2-7b"], "ntrex", "pol", ws, "u", False) - delta_bits(c_llama["qra-7b"], "ntrex", "pol", ws, "u", False)
        pl_seeds[f"seed_{sd}_10k"] = ci(eff)
    ws_big = make_weights(7, 32, 100000)
    eff_big = delta_bits(c_llama["leolm-llama2-7b"], "ntrex", "pol", ws_big, "u", False) - delta_bits(c_llama["qra-7b"], "ntrex", "pol", ws_big, "u", False)
    pl_seeds["seed_7_100k"] = ci(eff_big)
    # Windows 23..31 (no Polish NBSPs, description only)
    w_no_nbsp = make_weights(42, 9, 10000)
    def sub_tbl(t, c, l):
        return {(c, l2, f"u{lv}"): t[c, l2, f"u{lv}"][23:32] for l2 in ("eng", "pol", "deu") for lv in LEVELS}
    pl_no_nbsp = delta_bits(sub_tbl(c_llama["leolm-llama2-7b"], "ntrex", "pol"), "ntrex", "pol", w_no_nbsp, "u", False) - delta_bits(sub_tbl(c_llama["qra-7b"], "ntrex", "pol"), "ntrex", "pol", w_no_nbsp, "u", False)
    pl_seeds["windows_23_31_no_nbsp"] = ci(pl_no_nbsp)
    out["llama2_ntrex_pl_stability"] = pl_seeds

    # Mistral 3rd lang BG (BgGPT/Bielik, BgGPT/LeoLM) — same_text primary + per_token check for BG
    mistral = {}
    for c in ("ntrex", "wmt24pp"):
        bp = eval_pair(c_bggpt, c_bielik, c, "bul", "pol", "u", True)
        bp_tok = eval_pair(c_bggpt, c_bielik, c, "bul", "pol", "u", False)
        bl = eval_pair(c_bggpt, c_leolm, c, "bul", "deu", "u", True)
        bl_tok = eval_pair(c_bggpt, c_leolm, c, "bul", "deu", "u", False)
        agrees = (bp["verdict"] == "повторено" and bl["verdict"] == "повторено" and bp_tok["bul"]["lo"] > 0 and bl_tok["bul"]["lo"] > 0)
        mistral[c] = {
            "bg_pl_same_text": bp, "bg_pl_per_token_bul": bp_tok["bul"],
            "bg_de_same_text": bl, "bg_de_per_token_bul": bl_tok["bul"],
            "combined_verdict": "узгоджується" if agrees else ("не повторено" if "не повторено" in (bp["verdict"], bl["verdict"]) else "невизначено"),
        }
    w_bp = eval_pair(w_bggpt, w_bielik, "ntrex", "bul", "pol", "w", True)
    w_bp_tok = eval_pair(w_bggpt, w_bielik, "ntrex", "bul", "pol", "w", False)
    w_bl = eval_pair(w_bggpt, w_leolm, "ntrex", "bul", "deu", "w", True)
    w_bl_tok = eval_pair(w_bggpt, w_leolm, "ntrex", "bul", "deu", "w", False)
    w_agrees = (w_bp["verdict"] == "повторено" and w_bl["verdict"] == "повторено" and w_bp_tok["bul"]["lo"] > 0 and w_bl_tok["bul"]["lo"] > 0)
    mistral["weights_ntrex"] = {
        "bg_pl_same_text": w_bp, "bg_pl_per_token_bul": w_bp_tok["bul"],
        "bg_de_same_text": w_bl, "bg_de_per_token_bul": w_bl_tok["bul"],
        "combined_verdict": "узгоджується" if w_agrees else ("не повторено" if "не повторено" in (w_bp["verdict"], w_bl["verdict"]) else "невизначено"),
    }
    out["mistral_bg"] = mistral

    out_path = REPO / "results/2026-12-24_agy/critic/da13_recount.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    fmt = lambda x: f"{x['point']:+.3f} [{x['lo']:+.3f}, {x['hi']:+.3f}]"
    print("=== GATES ===")
    for k, v in gates.items():
        print(f"  {k}: {v}")
    print("\n=== LLAMA-2 (Qra-7b PL / LeoLM-Llama2 DE) ===")
    for k in ("ntrex", "wmt24pp", "weights_ntrex"):
        r = llama[k]
        print(f"  [{k}] PL {fmt(r['pol'])} | DE {fmt(r['deu'])} | mean {fmt(r['mean'])} -> {r['verdict']} | raw mean {fmt(r['raw_no_anchor']['mean'])}")
    print("\n=== LLAMA-2 NTREX PL STABILITY ===")
    for k, v in pl_seeds.items():
        print(f"  {k:22s}: {fmt(v)}")
    print("\n=== MISTRAL BG (same_text primary + per_token BG check) ===")
    for k in ("ntrex", "wmt24pp", "weights_ntrex"):
        r = mistral[k]
        print(f"  [{k}] BG/PL {fmt(r['bg_pl_same_text']['mean'])} (BG_tok {fmt(r['bg_pl_per_token_bul'])}) | BG/DE {fmt(r['bg_de_same_text']['mean'])} (BG_tok {fmt(r['bg_de_per_token_bul'])}) -> {r['combined_verdict']}")


if __name__ == "__main__":
    main()
