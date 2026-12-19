#!/usr/bin/env python3
"""Verdicts of E8 (results/2026-12-19_spectra/PLAN.md) from Spectra score files. No model is run.

Follows scripts/analyze_kvlib_h5_h4b.py: imports the committed analyze_matched_difficulty.py and
analyze_disparity_decomposition.py without editing them, replaces their SETS tables for one corpus,
includes BitNet and EuroLLM as context rows, and asserts EuroLLM's committed UK ratio_lt4 == 1.60 [1.17, 2.41].

Scores are expected in results/2026-12-19_spectra/scores/<model>/<scheme>_<lang>.txt, and numerical
replicates (--perturb-eps 1e-6) in results/2026-12-19_spectra/replicate/<model>/.
"""
from __future__ import annotations

import csv
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_disparity_decomposition as DEC  # noqa: E402
import analyze_matched_difficulty as M  # noqa: E402

RUN = "results/2026-12-19_spectra"
H3 = "results/2026-11-24_agent2/H3/scores"
CONTEXT = {"bitnet": "fp32", "eurollm": "fp"}
PRIMARY = "S3_s4r32"
SCHEMES = [PRIMARY, "S3V4_s4r32", "tenzo_int8"]
PAIRS = [
    ("560m", "floatlm-560m", "trilm-560m"),
    ("1.5b", "floatlm-1.5b", "trilm-1.5b"),
    ("2.4b", "floatlm-2.4b", "trilm-2.4b"),
]
MODELS = [m for _, fl, tr in PAIRS for m in (fl, tr)]
EUROLLM_CI = (1.17, 2.41)
N_WINDOWS, BOOT = 32, 10000


def scores_dir(sub: str = "scores") -> pathlib.Path:
    return ROOT / RUN / sub


def complete(model: str, scheme: str, sub: str = "scores") -> bool:
    for name in ("fp", scheme):
        for lang in ("en", "uk"):
            p = scores_dir(sub) / model / f"{name}_{lang}.txt"
            if not p.exists() or sorted(M.read_scores(p)) != list(range(N_WINDOWS)):
                return False
    return True


def run_committed_scripts(models: list[str]) -> None:
    all_models = {**CONTEXT, **{m: "fp" for m in models}}
    dirs = {m: H3 for m in CONTEXT} | {m: f"{RUN}/scores" for m in models}
    out = f"{RUN}/matched_difficulty"
    M.SETS = {
        "flores32_e8": dict(dir=H3, models=all_models, model_dirs=dirs, langs=["en", "uk"], schemes=SCHEMES)
    }
    sys.argv = ["analyze_matched_difficulty.py", "--out", out]
    M.main()
    with open(ROOT / out / "matched_difficulty.csv", encoding="utf-8") as f:
        row = next(
            r for r in csv.DictReader(f)
            if (r["model"], r["scheme"], r["lang"], r["variant"]) == ("eurollm", PRIMARY, "uk", "lt4")
        )
    got = (round(float(row["ratio_vs_en"]), 2), round(float(row["ratio_lo"]), 2), round(float(row["ratio_hi"]), 2))
    assert got == (1.60, *EUROLLM_CI), f"wrapper does not reproduce the committed EuroLLM ratio: {got}"
    DEC.SETS = []
    for base_dir, names in ((H3, CONTEXT), (f"{RUN}/scores", {m: "fp" for m in models})):
        DEC.SETS.append(("flores32_e8", base_dir, base_dir, names, ["en", "uk"], [PRIMARY]))
    sys.argv = ["analyze_disparity_decomposition.py", "--out", f"{RUN}/decomposition"]
    DEC.main()


def model_stats(model: str, scheme: str, idx: np.ndarray, sub: str = "scores") -> dict:
    """Point estimates and per-resample values, computed with functions of analyze_matched_difficulty."""
    arr = {}
    for lang in ("en", "uk"):
        d = scores_dir(sub) / model
        base, sch = M.read_scores(d / f"fp_{lang}.txt"), M.read_scores(d / f"{scheme}_{lang}.txt")
        S, C, B, D, N = M.per_window(base, sch, sorted(base))
        arr[lang] = dict(S=S, C=C, B=B, D=D, N=N)
    res = {}
    for tag, ix in (("point", None), ("boot", idx)):
        st = {lang: M.stats(v, ix) for lang, v in arr.items()}
        en, uk = st["en"], st["uk"]
        me = M.matched(en["S"], en["C"], en["C"], M.LT4)
        ml = M.matched(uk["S"], uk["C"], en["C"], M.LT4)
        rel_en, rel_uk = en["D"] / en["B"], uk["D"] / uk["B"]
        res[tag] = dict(
            kappa=uk["B"] / en["B"],
            phi=uk["N"] / en["N"],
            ratio_lt4=ml / me,
            diff_lt4=ml - me,
            en_matched=me,
            rel_en_pp=100 * rel_en,
            rel_uk_pp=100 * rel_uk,
            R_pp=100 * (rel_uk - rel_en),
        )
    en_matched_defined = M.ci(res["boot"]["en_matched"])[0] > 0
    rel_en_defined = M.ci(res["boot"]["rel_en_pp"])[0] > 0
    res["defined"] = bool(en_matched_defined and rel_en_defined)
    res["en_matched_defined"] = bool(en_matched_defined)
    res["rel_en_defined"] = bool(rel_en_defined)
    return res


def summarize(st: dict) -> dict:
    out = {
        "ratio_defined": bool(st["defined"]),
        "en_matched_defined": bool(st["en_matched_defined"]),
        "rel_en_defined": bool(st["rel_en_defined"]),
    }
    for key in st["point"]:
        out[key] = float(np.ravel(st["point"][key])[0])
        out[key + "_ci"] = [float(x) for x in M.ci(st["boot"][key])]
    return out


def contrast(a: dict, b: dict, key: str) -> dict:
    diff = a["boot"][key] - b["boot"][key]
    lo, hi = M.ci(diff)
    return dict(
        diff=float(np.ravel(a["point"][key])[0] - np.ravel(b["point"][key])[0]),
        ci=[float(lo), float(hi)],
    )


def eval_pairs(stats: dict) -> dict:
    per_size = {}
    p8a_list, p8b_list = [], []
    for sz, fl, tr in PAIRS:
        if fl not in stats or tr not in stats:
            per_size[sz] = {"p8a": "not_evaluated", "p8b": "not_evaluated"}
            continue
        s_fl, s_tr = stats[fl], stats[tr]
        d_ratio = contrast(s_tr, s_fl, "ratio_lt4")
        d_rel_uk = contrast(s_tr, s_fl, "rel_uk_pp")
        d_rel_en = contrast(s_tr, s_fl, "rel_en_pp")
        d_kappa = contrast(s_tr, s_fl, "kappa")
        d_R = contrast(s_tr, s_fl, "R_pp")
        d_diff = contrast(s_tr, s_fl, "diff_lt4")

        both_defined = bool(s_tr["defined"] and s_fl["defined"])
        if not both_defined:
            p8a = "inconclusive"
            p8a_reason = "undefined_ratio"
        elif d_ratio["diff"] > 0 and d_ratio["ci"][0] > 0:
            p8a = "confirmed"
            p8a_reason = "ci_above_0"
        elif d_ratio["diff"] < 0 and d_ratio["ci"][1] < 0:
            p8a = "refuted"
            p8a_reason = "ci_below_0"
        else:
            p8a = "inconclusive"
            p8a_reason = "ci_crosses_0"

        if d_rel_uk["ci"][0] > 0 and d_rel_en["ci"][0] > 0:
            p8b = "confirmed"
        elif d_rel_uk["ci"][1] < 0 and d_rel_en["ci"][1] < 0:
            p8b = "refuted"
        else:
            p8b = "inconclusive"

        p8a_list.append(p8a)
        p8b_list.append(p8b)
        per_size[sz] = dict(
            floatlm=fl,
            trilm=tr,
            both_ratio_defined=both_defined,
            trilm_ratio_defined=bool(s_tr["defined"]),
            floatlm_ratio_defined=bool(s_fl["defined"]),
            p8a=p8a,
            p8a_reason=p8a_reason,
            p8b=p8b,
            delta_ratio_lt4_trilm_minus_floatlm=d_ratio,
            delta_rel_uk_pp_trilm_minus_floatlm=d_rel_uk,
            delta_rel_en_pp_trilm_minus_floatlm=d_rel_en,
            delta_kappa_trilm_minus_floatlm=d_kappa,
            delta_R_pp_trilm_minus_floatlm=d_R,
            delta_diff_lt4_trilm_minus_floatlm=d_diff,
        )

    def overall(vs: list[str]) -> str:
        if len(vs) != len(PAIRS):
            return "not_evaluated"
        if all(v == "confirmed" for v in vs):
            return "confirmed"
        if all(v == "refuted" for v in vs):
            return "refuted"
        return "inconclusive"

    return dict(per_size=per_size, p8a_overall=overall(p8a_list), p8b_overall=overall(p8b_list))


def write_summary_csv(report: dict, out_path: pathlib.Path) -> None:
    fields = [
        "size", "model", "variant", "scheme", "ratio_defined",
        "kappa_uk", "kappa_lo", "kappa_hi", "phi_uk",
        "rel_en_pp", "rel_en_lo", "rel_en_hi",
        "rel_uk_pp", "rel_uk_lo", "rel_uk_hi",
        "R_pp", "R_lo", "R_hi",
        "en_matched", "en_matched_lo", "en_matched_hi",
        "ratio_lt4", "ratio_lt4_lo", "ratio_lt4_hi",
        "diff_lt4", "diff_lt4_lo", "diff_lt4_hi",
    ]
    rows = []
    size_of = {fl: sz for sz, fl, _ in PAIRS} | {tr: sz for sz, _, tr in PAIRS}
    var_of = {fl: "floatlm" for _, fl, _ in PAIRS} | {tr: "trilm" for _, _, tr in PAIRS}
    for m in MODELS:
        if m not in report["models"]:
            continue
        for s, st in report["models"][m].items():
            rows.append(
                {
                    "size": size_of[m],
                    "model": m,
                    "variant": var_of[m],
                    "scheme": s,
                    "ratio_defined": st["ratio_defined"],
                    "kappa_uk": f"{st['kappa']:.6f}",
                    "kappa_lo": f"{st['kappa_ci'][0]:.6f}",
                    "kappa_hi": f"{st['kappa_ci'][1]:.6f}",
                    "phi_uk": f"{st['phi']:.6f}",
                    "rel_en_pp": f"{st['rel_en_pp']:.4f}",
                    "rel_en_lo": f"{st['rel_en_pp_ci'][0]:.4f}",
                    "rel_en_hi": f"{st['rel_en_pp_ci'][1]:.4f}",
                    "rel_uk_pp": f"{st['rel_uk_pp']:.4f}",
                    "rel_uk_lo": f"{st['rel_uk_pp_ci'][0]:.4f}",
                    "rel_uk_hi": f"{st['rel_uk_pp_ci'][1]:.4f}",
                    "R_pp": f"{st['R_pp']:.4f}",
                    "R_lo": f"{st['R_pp_ci'][0]:.4f}",
                    "R_hi": f"{st['R_pp_ci'][1]:.4f}",
                    "en_matched": f"{st['en_matched']:.6f}",
                    "en_matched_lo": f"{st['en_matched_ci'][0]:.6f}",
                    "en_matched_hi": f"{st['en_matched_ci'][1]:.6f}",
                    "ratio_lt4": f"{st['ratio_lt4']:.4f}",
                    "ratio_lt4_lo": f"{st['ratio_lt4_ci'][0]:.4f}",
                    "ratio_lt4_hi": f"{st['ratio_lt4_ci'][1]:.4f}",
                    "diff_lt4": f"{st['diff_lt4']:.6f}",
                    "diff_lt4_lo": f"{st['diff_lt4_ci'][0]:.6f}",
                    "diff_lt4_hi": f"{st['diff_lt4_ci'][1]:.6f}",
                }
            )
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    idx = np.random.default_rng(0).integers(0, N_WINDOWS, size=(BOOT, N_WINDOWS))
    ready = [m for m in MODELS if complete(m, PRIMARY)]
    if not ready:
        print("e8: no complete model")
        return 0

    run_committed_scripts(ready)
    report: dict = {"complete_models": ready, "models": {}}
    for m in ready:
        report["models"][m] = {s: summarize(model_stats(m, s, idx)) for s in SCHEMES if complete(m, s)}
    primary_stats = {m: model_stats(m, PRIMARY, idx) for m in ready}
    report["primary"] = eval_pairs(primary_stats)

    rep_ready = [m for m in ready if complete(m, PRIMARY, "replicate")]
    if rep_ready:
        rep_stats = {m: model_stats(m, PRIMARY, idx, "replicate") for m in rep_ready}
        rep_eval = eval_pairs(rep_stats)
        agrees_p8a = {
            sz: (rep_eval["per_size"][sz]["p8a"] == report["primary"]["per_size"][sz]["p8a"])
            for sz, fl, tr in PAIRS
            if fl in rep_stats and tr in rep_stats
        }
        agrees_p8b = {
            sz: (rep_eval["per_size"][sz]["p8b"] == report["primary"]["per_size"][sz]["p8b"])
            for sz, fl, tr in PAIRS
            if fl in rep_stats and tr in rep_stats
        }
        report["replicate"] = dict(
            complete_models=rep_ready,
            models={m: summarize(s) for m, s in rep_stats.items()},
            eval=rep_eval,
            agrees_p8a_by_size=agrees_p8a,
            agrees_p8b_by_size=agrees_p8b,
            agrees_p8a_overall=(rep_eval["p8a_overall"] == report["primary"]["p8a_overall"]),
            agrees_p8b_overall=(rep_eval["p8b_overall"] == report["primary"]["p8b_overall"]),
        )

    out_dir = ROOT / RUN
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "verdict.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    write_summary_csv(report, out_dir / "summary_e8.csv")
    print(
        "e8:",
        json.dumps(
            {
                "p8a_overall": report["primary"]["p8a_overall"],
                "p8b_overall": report["primary"]["p8b_overall"],
                "per_size": {
                    sz: {"p8a": v["p8a"], "p8b": v["p8b"]}
                    for sz, v in report["primary"]["per_size"].items()
                },
                "replicate_agrees_p8a": report.get("replicate", {}).get("agrees_p8a_overall"),
                "replicate_agrees_p8b": report.get("replicate", {}).get("agrees_p8b_overall"),
            }
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
