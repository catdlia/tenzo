#!/usr/bin/env python3
"""Independent recount of the needle (long, part 2) L3 and L4 rules.

Data sources (scores.csv only; rows run in {lang}_f16, {lang}_q4_0; column official):
  Llama-3.1-8B  origin/claude/2026-12-22-long @ 56285dfa
    results/2026-12-22_long/data/cure_llama-3.1-8b/scores.csv
  Qwen2.5-7B    origin/claude/2026-12-22-long @ 56285dfa
    results/2026-12-22_long/data/needle_qwen2.5-7b/scores.csv
  Gemma-3-4B    origin/claude/2026-12-22-bits @ f523d22c
    results/2026-12-22_support/needle/data/needle_gemma-3-4b/lane{0,1}/scores.csv

Rules: results/2026-12-22_long/PLAN.md @56285dfa, section 2 (L3, L4), section 13
(L-A6, which replaces the L4 conditions of L-A1), and the 24.12 07:20 amendment
(floor model Qwen2.5-7B is reported beside the unchanged rule verdict; Gamma of
non-floor models is a description; L3 per model always separately).

Own code; no imports of core analysis code, and core needle.json was not opened
before these numbers were produced.
"""
from __future__ import annotations

import csv
import io
import json
import math
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
HERE = pathlib.Path(__file__).resolve().parent

B, SEED = 10000, 0
LANGS = ("en", "pl", "uk", "cs")
SLAVIC = ("pl", "uk", "cs")
MODELS = ("llama-3.1-8b", "qwen2.5-7b", "gemma-3-4b")
SOURCES = {
    "llama-3.1-8b": [
        ("56285dfa", "results/2026-12-22_long/data/cure_llama-3.1-8b/scores.csv"),
    ],
    "qwen2.5-7b": [
        ("56285dfa", "results/2026-12-22_long/data/needle_qwen2.5-7b/scores.csv"),
    ],
    "gemma-3-4b": [
        ("f523d22c", "results/2026-12-22_support/needle/data/needle_gemma-3-4b/lane0/scores.csv"),
        ("f523d22c", "results/2026-12-22_support/needle/data/needle_gemma-3-4b/lane1/scores.csv"),
    ],
}
# Gemma's main measure is MK only (L-A1 item 13: MV below 20% at selection).
MAIN_TYPES = {
    "llama-3.1-8b": ("mk", "mv"),
    "qwen2.5-7b": ("mk", "mv"),
    "gemma-3-4b": ("mk",),
}
EPS = 0.005


def show(ref: str, path: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{ref}:{path}"], text=True)


def load_all():
    """Return acc[model][lang][cond][type] = array(100,) of per-context accuracy."""
    out = {m: {lang: {"f16": {}, "q4_0": {}} for lang in LANGS} for m in MODELS}
    seen = {m: {lang: {"f16": set(), "q4_0": set()} for lang in LANGS} for m in MODELS}
    for model, files in SOURCES.items():
        for ref, path in files:
            for r in csv.DictReader(io.StringIO(show(ref, path))):
                run = r["run"]
                lang = r["lang"]
                if lang not in LANGS:
                    raise ValueError(f"unexpected lang {lang}")
                if run not in (f"{lang}_f16", f"{lang}_q4_0"):
                    continue  # L3/L4 use only f16 and q4_0
                cond = "f16" if run.endswith("_f16") else "q4_0"
                typ = r["type"]
                if typ not in ("mk", "mv"):
                    continue
                ok = int(r["official"])
                if ok not in (0, 1):
                    raise ValueError(f"official not 0/1: {ok}")
                ctx = int(r["context"])
                key = (ctx, typ)
                bucket = out[model][lang][cond].setdefault(typ, {})
                rec = bucket.setdefault(ctx, [0, 0])
                rec[0] += ok
                rec[1] += 1
                seen[model][lang][cond].add(ctx)
    acc = {}
    for m in MODELS:
        acc[m] = {}
        for lang in LANGS:
            acc[m][lang] = {}
            for cond in ("f16", "q4_0"):
                if seen[m][lang][cond] != set(range(100)):
                    raise ValueError(f"{m} {lang} {cond}: contexts not 0..99")
                acc[m][lang][cond] = {}
                for typ in ("mk", "mv"):
                    d = out[m][lang][cond].get(typ)
                    if d is None:
                        continue  # Gemma has both types in raw data, but main uses mk only
                    if sorted(d) != list(range(100)):
                        raise ValueError(f"{m} {lang} {cond} {typ}: missing contexts")
                    acc[m][lang][cond][typ] = np.array(
                        [d[c][0] / d[c][1] for c in range(100)], dtype=float
                    )
                    if typ == "mk" and not np.all([d[c][1] == 4 for c in range(100)]):
                        raise ValueError("MK questions per context != 4")
                    if typ == "mv" and not np.all([d[c][1] == 1 for c in range(100)]):
                        raise ValueError("MV questions per context != 1")
                for typ in ("mk", "mv"):
                    if typ not in acc[m][lang][cond]:
                        raise ValueError(f"{m} {lang} {cond}: missing type {typ}")
        # check both types exist for all four languages
        for lang in LANGS:
            for cond in ("f16", "q4_0"):
                for typ in ("mk", "mv"):
                    if typ not in acc[m][lang][cond]:
                        raise ValueError(f"{m} {lang} {cond} missing {typ}")
    return acc


def logit(x):
    x = np.asarray(x, dtype=float)
    return np.log((x + EPS) / (1.0 + EPS - x))


def make_draws(acc):
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, 100, size=(B, 100))
    res = {}
    for m in MODELS:
        types = MAIN_TYPES[m]
        # per-context main-measure accuracy: mean over types (MK for Gemma, 0.5*(MK+MV) otherwise)
        main = {}
        for lang in LANGS:
            main[lang] = {}
            for cond in ("f16", "q4_0"):
                arrs = [acc[m][lang][cond][t] for t in types]
                # each context has same number of each type; average types equally
                main[lang][cond] = np.mean(arrs, axis=0) if len(arrs) > 1 else arrs[0]

        def boot_mean(arr):
            # arr shape (100,) -> B+1 values: observed then B resamples
            return np.concatenate(([arr.mean()], arr[idx].mean(axis=1)))

        acc_mean = {lang: {cond: boot_mean(main[lang][cond]) for cond in ("f16", "q4_0")}
                    for lang in LANGS}
        # type logits (accuracy of each type, then logit)
        logit_mean = {lang: {} for lang in LANGS}
        for lang in LANGS:
            d_terms = []
            for typ in types:
                a_f = boot_mean(acc[m][lang]["f16"][typ])
                a_q = boot_mean(acc[m][lang]["q4_0"][typ])
                d_terms.append(logit(a_f) - logit(a_q))
            logit_mean[lang] = np.mean(d_terms, axis=0)  # mean over MK and MV logit declines
        # retained fraction / loss fraction based on main-measure accuracy
        frac_loss = {}
        for lang in LANGS:
            a_f = acc_mean[lang]["f16"]
            a_q = acc_mean[lang]["q4_0"]
            frac_loss[lang] = 1.0 - a_q / a_f

        # Delta model (q4 - f16), mean over four languages
        delta_model = np.mean([acc_mean[lang]["q4_0"] - acc_mean[lang]["f16"] for lang in LANGS], axis=0)
        # Gamma per model: Slavic mean decline minus EN decline
        g_points_model = np.mean([acc_mean[lang]["f16"] - acc_mean[lang]["q4_0"] for lang in SLAVIC], axis=0) \
                         - (acc_mean["en"]["f16"] - acc_mean["en"]["q4_0"])
        g_logit_model = np.mean([logit_mean[lang] for lang in SLAVIC], axis=0) - logit_mean["en"]
        g_frac_model = np.mean([frac_loss[lang] for lang in SLAVIC], axis=0) - frac_loss["en"]
        res[m] = dict(
            acc_mean=acc_mean,
            logit_decline=logit_mean,
            frac_loss=frac_loss,
            delta=delta_model,
            gamma_points=g_points_model,
            gamma_logit=g_logit_model,
            gamma_frac=g_frac_model,
        )
    return res


def summarize(arr, scale=1.0):
    a = np.asarray(arr, float)
    pt = float(a[0] * scale)
    draws = a[1:] * scale
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(point=pt, lo=float(lo), hi=float(hi), mean_draw=float(draws.mean()))


def verdict_l3(s):
    if s["hi"] < 0.0 and s["point"] <= -0.02:
        return "підтверджено"
    if s["lo"] > -0.02:
        return "зниження менше за 2 в. п."
    return "невизначено"


def verdict_l4(gp, gl, gf):
    if gp["lo"] > 0.0 and gp["point"] >= 0.02 and gl["lo"] > 0.0 and gf["lo"] > 0.0:
        return "підтверджено"
    if gp["hi"] < 0.02 and gf["hi"] < 0.025:
        return "різниця менша 2 в. п."
    # "залежить від шкали": points say one thing, another scale does not support it,
    # or the three scales do not even agree on the sign.
    points_pos = gp["lo"] > 0.0
    points_neg = gp["hi"] < 0.0
    logit_pos = gl["lo"] > 0.0
    logit_neg = gl["hi"] < 0.0
    frac_pos = gf["lo"] > 0.0
    frac_neg = gf["hi"] < 0.0
    if (points_pos and (gl["lo"] <= 0.0 or gf["lo"] <= 0.0)) or \
       (points_neg and (logit_pos or frac_pos)) or \
       (logit_pos and frac_neg) or (logit_neg and frac_pos):
        return "залежить від шкали"
    signs = (np.sign(gp["point"]), np.sign(gl["point"]), np.sign(gf["point"]))
    if not (signs[0] == signs[1] == signs[2]):
        return "залежить від шкали"
    return "невизначено"


def main():
    acc = load_all()
    res = make_draws(acc)

    def aggregate(models):
        d = np.mean([res[m]["delta"] for m in models], axis=0)
        gp = np.mean([res[m]["gamma_points"] for m in models], axis=0)
        gl = np.mean([res[m]["gamma_logit"] for m in models], axis=0)
        gf = np.mean([res[m]["gamma_frac"] for m in models], axis=0)
        return d, gp, gl, gf

    def pack(models, descriptive=False):
        d, gp, gl, gf = aggregate(models)
        d_s = summarize(d, 1.0)            # fraction units
        gp_s = summarize(gp, 1.0)
        gl_s = summarize(gl, 1.0)
        gf_s = summarize(gf, 1.0)
        out = dict(
            models=list(models),
            delta=dict(point_pp=d_s["point"] * 100, lo_pp=d_s["lo"] * 100, hi_pp=d_s["hi"] * 100),
            gamma_points=dict(point_pp=gp_s["point"] * 100, lo_pp=gp_s["lo"] * 100, hi_pp=gp_s["hi"] * 100),
            gamma_logits=gl_s,
            gamma_fraction=gf_s,
            gamma_fraction_pp=dict(point_pp=gf_s["point"] * 100, lo_pp=gf_s["lo"] * 100, hi_pp=gf_s["hi"] * 100),
            verdict_l3=verdict_l3(d_s),
            verdict_l4=verdict_l4(gp_s, gl_s, gf_s),
            descriptive=descriptive,
        )
        return out, (d_s, gp_s, gl_s, gf_s)

    all3, all3_raw = pack(MODELS)
    noqwen, noqwen_raw = pack(("llama-3.1-8b", "gemma-3-4b"), descriptive=True)

    # per-model L3 and Gamma (Gamma is description by 24.12 07:20 amendment)
    per_model = {}
    for m in MODELS:
        d = summarize(res[m]["delta"], 1.0)
        gp = summarize(res[m]["gamma_points"], 1.0)
        gl = summarize(res[m]["gamma_logit"], 1.0)
        gf = summarize(res[m]["gamma_frac"], 1.0)
        retained = {}
        for lang in LANGS:
            retained[lang] = float(res[m]["acc_mean"][lang]["q4_0"][0] / res[m]["acc_mean"][lang]["f16"][0])
        per_model[m] = dict(
            delta=dict(point_pp=d["point"] * 100, lo_pp=d["lo"] * 100, hi_pp=d["hi"] * 100),
            verdict_l3=verdict_l3(d),
            gamma_points=dict(point_pp=gp["point"] * 100, lo_pp=gp["lo"] * 100, hi_pp=gp["hi"] * 100),
            gamma_logits=gl,
            gamma_fraction=gf,
            gamma_fraction_pp=dict(point_pp=gf["point"] * 100, lo_pp=gf["lo"] * 100, hi_pp=gf["hi"] * 100),
            retained_main={
                **{lang: float(res[m]["acc_mean"][lang]["q4_0"][0] / res[m]["acc_mean"][lang]["f16"][0]) for lang in LANGS}
            },
            retained_mean=float(np.mean(list(retained.values()))),
            on_floor=bool(np.mean(list(retained.values())) < 0.25),
        )

    # per-language descriptive numbers for each model
    per_lang = {}
    for m in MODELS:
        per_lang[m] = {}
        for lang in LANGS:
            f = res[m]["acc_mean"][lang]["f16"]
            q = res[m]["acc_mean"][lang]["q4_0"]
            per_lang[m][lang] = dict(
                f16=float(f[0]), q4_0=float(q[0]),
                delta_pp=float(q[0] - f[0]) * 100,
                delta_lo_pp=float(np.percentile((q[1:] - f[1:]) * 100, 2.5)),
                delta_hi_pp=float(np.percentile((q[1:] - f[1:]) * 100, 97.5)),
                retained=float(q[0] / f[0]),
                logit_decline=float(res[m]["logit_decline"][lang][0]),
            )

    payload = dict(
        meta=dict(
            rule="PLAN.md @56285dfa sec.2 L3/L4, sec.13 L-A6, 24.12 07:20 amendment",
            bootstrap=dict(B=B, seed=SEED, unit="context number 0..99, shared across languages/models/conditions/types", ci="percentile 2.5/97.5"),
            main_measure="mean accuracy MK and MV with weight 1/2; Gemma-3-4B MK only",
            logit_formula="ln((x+0.005)/(1.005-x)); logit computed per MK and MV then averaged",
            gamma_fraction="Slavic mean loss fraction (1 - q4/f16) minus EN loss fraction",
        ),
        all3=all3,
        without_qwen2_5=noqwen,
        per_model=per_model,
        per_language=per_lang,
    )
    out_path = HERE / "recount_needle.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def fmt(x):
        return f"{x:+.2f}"

    print("=== ALL 3 MODELS (rule verdict) ===")
    print("Delta L3", all3["delta"], all3["verdict_l3"])
    print("Gamma points", all3["gamma_points"], "logits", all3["gamma_logits"],
          "frac", all3["gamma_fraction"], "frac_pp", all3["gamma_fraction_pp"])
    print("L4 verdict:", all3["verdict_l4"])
    print("\n=== WITHOUT Qwen2.5-7B (description) ===")
    print("Delta L3", noqwen["delta"], noqwen["verdict_l3"])
    print("Gamma points", noqwen["gamma_points"], "logits", noqwen["gamma_logits"],
          "frac", noqwen["gamma_fraction"], "frac_pp", noqwen["gamma_fraction_pp"])
    print("L4 verdict:", noqwen["verdict_l4"])
    print("\n=== PER MODEL ===")
    for m in MODELS:
        x = per_model[m]
        print(m, "delta_pp", x["delta"], "L3", x["verdict_l3"],
              "retained_mean", round(x["retained_mean"], 4), "on_floor", x["on_floor"])
        print("   gamma_points", x["gamma_points"], "logits", x["gamma_logits"],
              "frac", x["gamma_fraction"], "frac_pp", x["gamma_fraction_pp"])
    print("\n=== PER LANGUAGE ===")
    for m in MODELS:
        print(m)
        for lang in LANGS:
            x = per_lang[m][lang]
            print(f"  {lang}: f16={x['f16']:.4f} q4={x['q4_0']:.4f} delta={fmt(x['delta_pp'])} "
                  f"[{fmt(x['delta_lo_pp'])},{fmt(x['delta_hi_pp'])}] retained={x['retained']:.4f} "
                  f"logit_decline={x['logit_decline']:+.4f}")


if __name__ == "__main__":
    main()
