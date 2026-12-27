#!/usr/bin/env python3
"""Independent D-A21 recount from raw windows.csv @ f3c836d6 (branch agent2/2026-12-24-agy).

Own code; no imports of scripts/bits_da21.py / bits_da20.py / bits_da16.py.
Core results/2026-12-22_support/da21/verdict.json (branch claude/2026-12-22-bits) is not opened before own numbers.

Rule PLAN §24 (with agy review), separately for NTREX and WMT24++, per token, L=16, paired bootstrap 10 000
(seed 0, default_rng(0) window draws):
  effect for deu = delta(FR model, deu) - delta(DE model, deu);
  effect for fra = delta(DE model, fra) - delta(FR model, fra);
  mean = 0.5*(effect_deu + effect_fra);
  "не повторено" first if mean hi < 0.12;
  "повторено" if both deu and fra lower bounds > 0; else "невизначено";
  overall = worst corpus.
Gate: cross NLL on WMT24++: NLL(DE, deu) < NLL(FR, deu) and NLL(FR, fra) < NLL(DE, fra).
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
REF = "f3c836d6"
BASE = "results/2026-12-24_agy/da21"
MODELS = ("qwen3-8b", "qwen3-8b-de", "qwen3-8b-fr")
LANGS = ("eng", "deu", "fra", "pol", "ces", "bul", "tur", "ell", "ukr")
UNTAUGHT = ("ukr", "pol", "ces", "bul", "tur", "ell")
LEVELS = (8, 11, 16, 23, 32, 64)
B, SEED = 10000, 0
CORPORA = ("ntrex", "wmt24pp")


def show(path: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REF}:{BASE}/{path}"], text=True)


def load_windows(name: str, corpus: str, nw: int):
    rows = {}
    for r in csv.DictReader(io.StringIO(show(f"{name}/windows.csv"))):
        if r["corpus"] != corpus:
            continue
        sch = r["scheme"]
        key = "fp" if sch == "fp" else (int(sch[1:]) if sch.startswith("u") and sch[1:].isdigit() and int(sch[1:]) in LEVELS else None)
        if key is None:
            continue
        by = rows.setdefault(r["lang"], {}).setdefault(key, {})
        by[int(r["window"])] = (float(r["n"]), float(r["kl_sum"]), float(r["lp_fp_sum"]))
    out = {}
    for lang, bys in rows.items():
        out[lang] = {}
        for key, byw in bys.items():
            ws = sorted(byw)
            assert ws == list(range(nw)), (name, corpus, lang, key, len(ws), nw)
            out[lang][key] = dict(n=np.array([byw[w][0] for w in ws]),
                                  kl=np.array([byw[w][1] for w in ws]),
                                  lp=np.array([byw[w][2] for w in ws]))
    return out


def one_draws(rng, nw: int, b: int = B):
    idx = rng.integers(0, nw, (b, nw))
    C = np.zeros((b + 1, nw), dtype=float)
    C[0] = 1.0
    np.add.at(C, (np.repeat(np.arange(1, b + 1), nw), idx.ravel()), 1.0)
    return C


def make_draws(nw_ntrex: int, nw_wmt: int):
    rng = np.random.default_rng(SEED)
    one_draws(rng, nw_ntrex)  # same stream position as draws() in the earlier sibling recounts: first draw discarded
    return dict(ntrex=one_draws(rng, nw_ntrex), wmt24pp=one_draws(rng, nw_wmt))


def delta_from_curves(curves: dict, target, levels=LEVELS, clip=(-1.0, 2.0)):
    ls = sorted(levels)
    bits = np.log2(np.array(ls, dtype=float))
    kk = np.stack([curves[L] for L in ls], -1)
    y = np.log(np.maximum(kk, 1e-300))
    t = np.log(np.maximum(np.asarray(target, dtype=float), 1e-300))
    above = y > t[..., None]
    n = len(ls)
    last = np.where(above.any(-1), n - 1 - np.argmax(above[..., ::-1], -1), -1)
    i = np.clip(last, 0, n - 2)
    y0 = np.take_along_axis(y, i[..., None], -1)[..., 0]
    y1 = np.take_along_axis(y, i[..., None] + 1, -1)[..., 0]
    den = np.where(np.abs(y1 - y0) < 1e-300, 1e-300, y1 - y0)
    b = bits[i] + (t - y0) * (bits[i + 1] - bits[i]) / den
    d = b - 4.0
    d = np.where((b < bits[0] - 1) | (b > bits[-1] + 1), np.nan, d)
    if clip is not None:
        d = np.clip(d, clip[0], clip[1])
    return d


def deltas(w: dict, models, langs, C: np.ndarray, unit: str):
    out = {m: {} for m in models}
    for m in models:
        en = w[m]["eng"][16]
        if unit == "per_token":
            target = (C @ en["kl"]) / (C @ en["n"])
            denom = lambda d: C @ d["n"]
        else:
            target = C @ en["kl"]
            denom = lambda d: 1.0
        for lang in langs:
            curves = {L: (C @ w[m][lang][L]["kl"]) / denom(w[m][lang][L]) for L in LEVELS}
            out[m][lang] = delta_from_curves(curves, target=target)
    return out


def ci(arr) -> dict:
    arr = np.asarray(arr, float)
    good = arr[1:][np.isfinite(arr[1:])]
    return dict(point=float(arr[0]), lo=float(np.percentile(good, 2.5)), hi=float(np.percentile(good, 97.5)),
                nan=int((~np.isfinite(arr[1:])).sum()))


def fmt(q: dict) -> str:
    return f"{q['point']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}]"


def nll_total(w: dict, model: str, lang: str) -> float:
    d = w[model][lang]["fp"]
    return float(-d["lp"].sum())


def rule(per_deu, per_fra, per_mean):
    if per_mean["hi"] < 0.12:
        return "не повторено"
    if per_deu["lo"] > 0 and per_fra["lo"] > 0:
        return "повторено"
    return "невизначено"


def main() -> int:
    reasons = []
    loaded, metas = {}, {}
    hwset, gnset = set(), set()
    # Determine window counts per corpus from base and assert all models/languages match.
    nws = {}
    base_rows = list(csv.DictReader(io.StringIO(show("qwen3-8b/windows.csv"))))
    for corpus in CORPORA:
        ws = sorted({int(r["window"]) for r in base_rows if r["corpus"] == corpus})
        assert ws == list(range(len(ws)))
        nws[corpus] = len(ws)
    for corpus in CORPORA:
        for name in MODELS:
            m = json.loads(show(f"{name}/meta.json"))
            w = load_windows(name, corpus, nws[corpus])
            metas.setdefault(name, m)
            loaded[name, corpus] = w
            if m.get("regime") != "legacy32":
                reasons.append(f"{name}: regime {m.get('regime')} != legacy32")
            if not m.get("split"):
                reasons.append(f"{name}: split is not true")
            gn = m.get("gpu_names") or []
            if len(gn) != 2:
                reasons.append(f"{name}: expected two gpu_names, got {gn}")
            else:
                gnset.add(tuple(gn))
            eg = m.get("eager_max_abs_dlp")
            if eg is None or eg >= 1e-3:
                reasons.append(f"{name}: eager gate {eg}")
            info = m.get("info", {})
            if not info.get("torch") or not info.get("transformers") or not info.get("gpus"):
                reasons.append(f"{name}: incomplete hardware")
            else:
                hwset.add((tuple(info["gpus"]), info.get("torch"), info.get("transformers")))
            for lang in LANGS:
                if lang not in w or "fp" not in w[lang] or any(L not in w[lang] for L in LEVELS):
                    reasons.append(f"missing {name} {corpus} {lang}")
                    continue
                ks = [w[lang][L]["kl"].sum() for L in LEVELS]
                if not np.isfinite(ks).all() or not all(np.diff(ks) < 0):
                    reasons.append(f"KL not falling/finite {name} {corpus} {lang}")
    if len(hwset) > 1:
        reasons.append(f"different hardware: {sorted(map(str, hwset))}")
    if len(gnset) > 1:
        reasons.append(f"different GPU names: {sorted(gnset)}")
    # Vocabulary/token identity gate: tokens (fp n) equal on all 9 languages and both corpora.
    for corpus in CORPORA:
        wb = loaded["qwen3-8b", corpus]
        for name in ("qwen3-8b-de", "qwen3-8b-fr"):
            w = loaded[name, corpus]
            for lang in LANGS:
                if lang in wb and lang in w and not np.array_equal(wb[lang]["fp"]["n"], w[lang]["fp"]["n"]):
                    reasons.append(f"tokens differ {name} vs base {corpus} {lang}")
    # Cross NLL gate on WMT24++.
    wb = loaded["qwen3-8b", "wmt24pp"]
    wde = loaded["qwen3-8b-de", "wmt24pp"]
    wfr = loaded["qwen3-8b-fr", "wmt24pp"]
    nll_cross = dict(
        nll_de_deu=nll_total({"qwen3-8b-de": wde}, "qwen3-8b-de", "deu"),
        nll_fr_deu=nll_total({"qwen3-8b-fr": wfr}, "qwen3-8b-fr", "deu"),
        nll_fr_fra=nll_total({"qwen3-8b-fr": wfr}, "qwen3-8b-fr", "fra"),
        nll_de_fra=nll_total({"qwen3-8b-de": wde}, "qwen3-8b-de", "fra"),
    )
    nll_cross["gate_pass"] = bool(nll_cross["nll_de_deu"] < nll_cross["nll_fr_deu"] and
                                  nll_cross["nll_fr_fra"] < nll_cross["nll_de_fra"])
    if not nll_cross["gate_pass"]:
        reasons.append(f"cross NLL gate failed on WMT24++: {nll_cross}")
    if reasons:
        print("GATES FAILED:", sorted(set(reasons)))
        return 1

    Cs = make_draws(nws["ntrex"], nws["wmt24pp"])
    out = dict(source_ref=REF, bootstrap=dict(draws=B, seed=SEED, method="paired over windows, default_rng(0)"),
               gates=dict(passed=True, cross_nll_wmt24pp=nll_cross, hardware=sorted(map(str, hwset))[0]),
               n_windows=nws, corpora={})
    mA, lA = "qwen3-8b-de", "deu"
    mB, lB = "qwen3-8b-fr", "fra"
    for corpus in CORPORA:
        w = {m: loaded[m, corpus] for m in MODELS}
        C = Cs[corpus]
        dP = deltas(w, MODELS, LANGS, C, "per_token")
        dS = deltas(w, MODELS, LANGS, C, "same_text")
        eA_p = dP[mB][lA] - dP[mA][lA]
        eB_p = dP[mA][lB] - dP[mB][lB]
        eM_p = 0.5 * (eA_p + eB_p)
        eA_s = dS[mB][lA] - dS[mA][lA]
        eB_s = dS[mA][lB] - dS[mB][lB]
        eM_s = 0.5 * (eA_s + eB_s)
        qA_p, qB_p, qM_p = ci(eA_p), ci(eB_p), ci(eM_p)
        qA_s, qB_s, qM_s = ci(eA_s), ci(eB_s), ci(eM_s)
        v = rule(qA_p, qB_p, qM_p)
        cp = dict(
            per_token={lA: qA_p, lB: qB_p, "mean": qM_p},
            same_text={lA: qA_s, lB: qB_s, "mean": qM_s},
            verdict=v,
        )
        # Without English anchor: 0.5*log2(KL_sibling / KL_own) at L=16; per token or same text.
        no_anchor = {}
        for unit in ("per_token", "same_text"):
            raw = {}
            for lang, own, sib in ((lA, mA, mB), (lB, mB, mA)):
                def kl16(m):
                    d = w[m][lang][16]
                    return (C @ d["kl"]) / (C @ d["n"]) if unit == "per_token" else (C @ d["kl"])
                raw[lang] = 0.5 * np.log2(kl16(sib) / kl16(own))
            no_anchor[unit] = {lang: ci(raw[lang]) for lang in (lA, lB)}
            no_anchor[unit]["mean"] = ci(0.5 * (raw[lA] + raw[lB]))
        cp["without_english"] = no_anchor
        # Against base: delta(base) - delta(model), both units.
        against = {}
        for model, lang in ((mA, lA), (mB, lB)):
            for unit, dlt in (("per_token", dP), ("same_text", dS)):
                against[f"{model}|{unit}|{lang}"] = ci(dlt["qwen3-8b"][lang] - dlt[model][lang])
        cp["against_base"] = against
        # NLL ratios to base (taught model/language); also cross values for transparency.
        base_nll = {lang: nll_total(w, "qwen3-8b", lang) for lang in (lA, lB)}
        cp["nll_taught_over_base"] = {
            f"{mA}|{lA}": nll_total(w, mA, lA) / base_nll[lA],
            f"{mB}|{lB}": nll_total(w, mB, lB) / base_nll[lB],
        }
        cp["nll_cross"] = {
            f"{mA}|{lA}_over_{mB}": nll_total(w, mA, lA) / nll_total(w, mB, lA),
            f"{mB}|{lB}_over_{mA}": nll_total(w, mB, lB) / nll_total(w, mA, lB),
        }
        cp["nll_ratios"] = {
            "DE_deu_over_FR_deu": nll_total(w, mA, lA) / nll_total(w, mB, lA),
            "FR_fra_over_DE_fra": nll_total(w, mB, lB) / nll_total(w, mA, lB),
            "DE_deu_over_base_deu": nll_total(w, mA, lA) / base_nll[lA],
            "FR_fra_over_base_fra": nll_total(w, mB, lB) / base_nll[lB],
            "base_deu_over_DE_deu": base_nll[lA] / nll_total(w, mA, lA),
            "base_fra_over_FR_fra": base_nll[lB] / nll_total(w, mB, lB),
        }
        # Placebo over six untaught non-English languages: max |effect(x)-effect(y)|/2.
        placebo = {}
        for unit, dlt in (("per_token", dP), ("same_text", dS)):
            pairs = {}
            for i in range(len(UNTAUGHT)):
                for j in range(i + 1, len(UNTAUGHT)):
                    x, y = UNTAUGHT[i], UNTAUGHT[j]
                    diff = np.abs((dlt[mB][x] - dlt[mA][x]) - (dlt[mB][y] - dlt[mA][y])) / 2
                    pairs[f"{x}-{y}"] = ci(diff)
            best = max(pairs, key=lambda k: pairs[k]["point"])
            placebo[unit] = dict(max_pair=best, max_point=pairs[best]["point"], max_ci=pairs[best], pairs=pairs)
        cp["placebo"] = placebo
        out["corpora"][corpus] = cp
        print(f"=== {corpus} (bootstrap {B}) ===")
        for unit, qs in (("per_token", cp["per_token"]), ("same_text", cp["same_text"])):
            print(f"  {unit}: deu {fmt(qs[lA])}; fra {fmt(qs[lB])}; mean {fmt(qs['mean'])}")
        print(f"  verdict: {v}")
        print(f"  without_english: " + "; ".join(
            f"{unit} mean {fmt(no_anchor[unit]['mean'])} deu {fmt(no_anchor[unit][lA])} fra {fmt(no_anchor[unit][lB])}"
            for unit in ("per_token", "same_text")))
        print("  against_base: " + "; ".join(f"{k} {fmt(q)}" for k, q in against.items()))
        print(f"  nll_over_base: {cp['nll_taught_over_base']} cross: {cp['nll_cross']}")
        print("  placebo: " + "; ".join(f"{u} {placebo[u]['max_pair']} {fmt(placebo[u]['max_ci'])}" for u in ("per_token", "same_text")))
    # Worst corpus for overall verdict.
    rank = {"не повторено": 2, "невизначено": 1, "повторено": 0}
    overall = max((out["corpora"][c]["verdict"] for c in CORPORA), key=lambda x: rank[x])
    out["verdict"] = overall
    print(f"OVERALL verdict: {overall}")
    (HERE / "recount_da21.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
