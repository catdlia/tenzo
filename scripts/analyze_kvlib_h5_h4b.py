#!/usr/bin/env python3
"""Verdicts of H5 and H4b (results/2026-12-18_kvlib/PLAN.md) from score files. No model is run.

The committed analysis scripts are imported, not edited: their SETS tables are replaced for one corpus per call (so each
corpus gets a fresh bootstrap stream, seed 0). The committed BitNet and EuroLLM scores are included in every corpus as
context rows; EuroLLM's UK ratio_lt4 must come out as the committed 1.60 [1.17, 2.41], which checks the wrapper.

Scores are expected in results/2026-12-18_kvlib/{h5,h4b}/scores/<model>/<scheme>_<lang>.txt. A verdict is produced
only when every file it needs holds all 32 windows. {h5,h4b}/replicate/<model>/ holds the numerical replicate of
amendment A1 (noise on the embeddings); its verdict is reported next to the primary one and decides nothing.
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

RUN = "results/2026-12-18_kvlib"
H3 = "results/2026-11-24_agent2/H3/scores"
CONTEXT = {"bitnet": "fp32", "eurollm": "fp"}
PRIMARY = "S3_s4r32"
SCHEMES = [PRIMARY, "S3V4_s4r32", "tenzo_int8"]
H5_MODELS = ["qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b"]
H5_LARGE = "qwen2.5-7b"
H4B_MODELS = ["olmo-2-1b", "olmo-2-7b"]
EUROLLM_CI = (1.17, 2.41)
N_WINDOWS, BOOT = 32, 10000


def scores_dir(corpus: str, sub: str = "scores") -> pathlib.Path:
    return ROOT / RUN / corpus / sub


def complete(corpus: str, model: str, scheme: str, sub: str = "scores") -> bool:
    for name in ("fp", scheme):
        for lang in ("en", "uk"):
            p = scores_dir(corpus, sub) / model / f"{name}_{lang}.txt"
            if not p.exists() or sorted(M.read_scores(p)) != list(range(N_WINDOWS)):
                return False
    return True


def run_committed_scripts(corpus: str, models: list[str]) -> None:
    all_models = {**CONTEXT, **{m: "fp" for m in models}}
    dirs = {m: H3 for m in CONTEXT} | {m: f"{RUN}/{corpus}/scores" for m in models}
    out = f"{RUN}/{corpus}/matched_difficulty"
    M.SETS = {f"flores32_{corpus}": dict(dir=H3, models=all_models, model_dirs=dirs, langs=["en", "uk"],
                                         schemes=SCHEMES)}
    sys.argv = ["analyze_matched_difficulty.py", "--out", out]
    M.main()
    with open(ROOT / out / "matched_difficulty.csv") as f:
        row = next(r for r in csv.DictReader(f) if (r["model"], r["scheme"], r["lang"], r["variant"]) ==
                   ("eurollm", PRIMARY, "uk", "lt4"))
    got = (round(float(row["ratio_vs_en"]), 2), round(float(row["ratio_lo"]), 2), round(float(row["ratio_hi"]), 2))
    assert got == (1.60, *EUROLLM_CI), f"wrapper does not reproduce the committed EuroLLM ratio: {got}"
    DEC.SETS = []
    for base_dir, names in ((H3, CONTEXT), (f"{RUN}/{corpus}/scores", {m: "fp" for m in models})):
        DEC.SETS.append((f"flores32_{corpus}", base_dir, base_dir, names, ["en", "uk"], [PRIMARY]))
    sys.argv = ["analyze_disparity_decomposition.py", "--out", f"{RUN}/{corpus}/decomposition"]
    DEC.main()


def model_stats(corpus: str, model: str, scheme: str, idx: np.ndarray, sub: str = "scores") -> dict:
    """Point estimates and per-resample values, computed with the functions of analyze_matched_difficulty."""
    arr = {}
    for lang in ("en", "uk"):
        d = scores_dir(corpus, sub) / model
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
        res[tag] = dict(kappa=uk["B"] / en["B"], phi=uk["N"] / en["N"], ratio_lt4=ml / me, diff_lt4=ml - me,
                        en_matched=me, rel_en_pp=100 * rel_en, rel_uk_pp=100 * rel_uk, R_pp=100 * (rel_uk - rel_en))
    res["defined"] = M.ci(res["boot"]["en_matched"])[0] > 0
    return res


def summarize(st: dict) -> dict:
    out = {"ratio_defined": bool(st["defined"])}
    for key in st["point"]:
        out[key] = float(np.ravel(st["point"][key])[0])
        out[key + "_ci"] = list(M.ci(st["boot"][key]))
    return out


def contrast(a: dict, b: dict, key: str) -> dict:
    diff = a["boot"][key] - b["boot"][key]
    return dict(diff=float(np.ravel(a["point"][key])[0] - np.ravel(b["point"][key])[0]), ci=list(M.ci(diff)))


def h5_verdict(stats: dict, small: str, mid: str, large: str, chain: list[str]) -> dict:
    kappas = [float(stats[m]["point"]["kappa"][0]) for m in chain]
    k = contrast(stats[small], stats[large], "kappa")
    a = all(x > y for x, y in zip(kappas, kappas[1:])) and k["ci"][0] > 0
    r = contrast(stats[small], stats[large], "ratio_lt4")
    g = contrast(stats[mid], stats[large], "ratio_lt4")
    defined = all(stats[m]["defined"] for m in chain)
    b, c = r["ci"][0] > 0, g["diff"] > 0
    if not a:
        verdict = "manipulation_failed"
    elif not defined:
        verdict = "inconclusive"
    elif b and c:
        verdict = "competence_within_tokenizer"
    elif b:
        verdict = "confounded_with_head_dim"
    elif r["ci"][1] < 0:
        verdict = "competence_not_supported"
    else:
        verdict = "inconclusive"
    return dict(verdict=verdict, models=chain, kappa=kappas, kappa_small_minus_large=k,
                ratio_small_minus_large=r, ratio_mid_minus_large=g, a=bool(a), b=bool(b), c=bool(c),
                diff_vs_en_small_minus_large=contrast(stats[small], stats[large], "diff_lt4"))


def h4b_verdict(st: dict) -> str:
    kappa, ratio = float(st["point"]["kappa"][0]), float(st["point"]["ratio_lt4"][0])
    lo, hi = M.ci(st["boot"]["ratio_lt4"])
    if kappa < 2.5:
        return "uninformative_control"
    if not st["defined"]:
        return "inconclusive"
    if ratio >= 3.0 and (lo > EUROLLM_CI[1] or hi < EUROLLM_CI[0]):
        return "not_ternary_specific"
    if ratio <= 2.0:
        return "ternary_weights"
    return "inconclusive"


def main() -> int:
    idx = np.random.default_rng(0).integers(0, N_WINDOWS, size=(BOOT, N_WINDOWS))
    for corpus, models in (("h5", H5_MODELS + [H5_LARGE]), ("h4b", H4B_MODELS)):
        ready = [m for m in models if complete(corpus, m, PRIMARY)]
        if not ready:
            print(f"{corpus}: no complete model")
            continue
        run_committed_scripts(corpus, ready)
        report: dict = {"complete_models": ready, "models": {}}
        for m in ready:
            report["models"][m] = {s: summarize(model_stats(corpus, m, s, idx)) for s in SCHEMES
                                   if complete(corpus, m, s)}
        stats = {m: model_stats(corpus, m, PRIMARY, idx) for m in ready}
        if corpus == "h5":
            if all(m in ready for m in H5_MODELS):
                report["primary"] = h5_verdict(stats, H5_MODELS[0], H5_MODELS[1], H5_MODELS[2], H5_MODELS)
            else:
                report["primary"] = {"verdict": "not_evaluated", "missing": sorted(set(H5_MODELS) - set(ready))}
            if all(m in ready for m in H5_MODELS + [H5_LARGE]):
                report["with_7b"] = h5_verdict(stats, H5_MODELS[0], H5_MODELS[1], H5_LARGE, H5_MODELS + [H5_LARGE])
        else:
            report["verdicts"] = {m: h4b_verdict(stats[m]) for m in ready}
        rep = {m: model_stats(corpus, m, PRIMARY, idx, "replicate") for m in ready
               if complete(corpus, m, PRIMARY, "replicate")}
        if rep:
            report["replicate"] = {"models": {m: summarize(s) for m, s in rep.items()}}
            if corpus == "h5" and all(m in rep for m in H5_MODELS):
                report["replicate"]["primary"] = h5_verdict(rep, H5_MODELS[0], H5_MODELS[1], H5_MODELS[2], H5_MODELS)
                report["replicate"]["agrees"] = report["replicate"]["primary"]["verdict"] == report["primary"]["verdict"]
            if corpus == "h4b":
                report["replicate"]["verdicts"] = {m: h4b_verdict(s) for m, s in rep.items()}
                report["replicate"]["agrees"] = all(report["replicate"]["verdicts"][m] == report["verdicts"][m]
                                                    for m in rep)
        # descriptive fp32 re-run of the H4 reference (PLAN, H4b regime caveat); the rule keeps the committed interval
        if corpus == "h4b" and complete(corpus, "eurollm-1.7b", PRIMARY, "sensitivity"):
            report["sensitivity_eurollm_fp32"] = summarize(
                model_stats(corpus, "eurollm-1.7b", PRIMARY, idx, "sensitivity"))
        path = ROOT / RUN / corpus / "verdict.json"
        path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
        print(f"{corpus}:", json.dumps({k: (v["verdict"] if isinstance(v, dict) and "verdict" in v else v)
                                        for k, v in report.items() if k in ("primary", "with_7b", "verdicts")}),
              "replicate agrees:", report.get("replicate", {}).get("agrees"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
