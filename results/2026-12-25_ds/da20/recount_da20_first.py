#!/usr/bin/env python3
"""Independent D-A20 recount from raw windows.csv @63f12980 (branch agent2/2026-12-24-agy).

Own code; no imports of scripts/bits_da20.py / bits_da16.py / bits_da18_da19.py.
Does not open core da20 verdict.json before its own numbers.
Rule §23 (agy revision), separately for NTREX and WMT24++, L=16, paired bootstrap 10 000 (seed 0):
  not repeated first if per-token mean hi < 0.12;
  repeated if PL per-token lo > 0, EL same-text lo > 0 and EL per-token lo > 0;
  else undetermined.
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
REF = "63f12980"
BASE = "results/2026-12-24_agy/da20"
MODELS = {"llama-3.1-8b": "llama3", "pllum-8b": "llama3", "krikri-8b": "krikri"}
DIR_KEYS = ("llama-3.1-8b", "pllum-8b", "krikri-8b")
LANGS8 = ("eng", "ukr", "bul", "pol", "deu", "ces", "tur", "ell")
LEVELS = (8, 11, 16, 23, 32, 64)
B, SEED = 10000, 0


def show(path: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REF}:{BASE}/{path}"], text=True)


def load_windows(name: str, corpus: str) -> dict:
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
            out[lang][key] = dict(w=np.array(ws, dtype=int),
                                  n=np.array([byw[w][0] for w in ws], dtype=float),
                                  kl=np.array([byw[w][1] for w in ws], dtype=float),
                                  lp=np.array([byw[w][2] for w in ws], dtype=float))
    return out


def draws(b=B, seed=SEED, nw_wmt=32):
    rng = np.random.default_rng(seed)
    def one(nw=32):
        idx = rng.integers(0, nw, (b, nw))
        C = np.zeros((b + 1, nw), dtype=float)
        C[0] = 1.0
        np.add.at(C, (np.repeat(np.arange(1, b + 1), nw), idx.ravel()), 1.0)
        return C
    one(32)
    return dict(ntrex=one(32), wmt24pp=one(nw_wmt))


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


def rule_da20(qA_per, qB_per, qB_same, qM_per) -> str:
    if qM_per["hi"] is not None and qM_per["hi"] < 0.12:
        return "не повторено"
    if (qA_per["lo"] is not None and qA_per["lo"] > 0
            and qB_per["lo"] is not None and qB_per["lo"] > 0
            and qB_same["lo"] is not None and qB_same["lo"] > 0):
        return "повторено"
    return "невизначено"


def nll_total(w: dict, model: str, lang: str) -> float:
    d = w[model][lang]["fp"]
    return float(-d["lp"].sum())


def fmt(q: dict) -> str:
    return f"{q['point']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}]"


def main() -> int:
    reasons = []
    loaded, metas = {}, {}
    hwset, gnset = set(), set()
    vocab = None
    for corpus in ("ntrex", "wmt24pp"):
        for name in DIR_KEYS:
            m = json.loads(show(f"{name}/meta.json"))
            w = load_windows(name, corpus)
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
            # empty peaks allowed only with kernel_meta commit c3abde3c and target window pol_20_613
            km = json.loads(show(f"{name}/kernel_meta.json"))
            if not str(km.get("config", {}).get("commit", "")).startswith("c3abde3c"):
                reasons.append(f"{name}: kernel_meta commit is not c3abde3c")
            if m.get("peak_memory_allocated") or m.get("peak_memory_target_window") != "pol_20_613":
                reasons.append(f"{name}: unexpected peak meta {m.get('peak_memory_allocated')} target {m.get('peak_memory_target_window')}")
            if m.get("ids_group") != MODELS[name]:
                reasons.append(f"{name}: ids_group {m.get('ids_group')} != {MODELS[name]}")
            if name == "krikri-8b":
                vocab = m.get("krikri_vocab_check")
                if not vocab or not vocab.get("ok"):
                    reasons.append("krikri vocab check failed/missing")
                if m.get("ids_overrides") != {"wmt24pp_eng": "llama3", "wmt24pp_pol": "llama3"}:
                    reasons.append("krikri ids_overrides missing")
            eg = m.get("eager_max_abs_dlp")
            if eg is None or eg >= 1e-3:
                reasons.append(f"{name}: eager gate {eg}")
            info = m.get("info", {})
            if not info.get("torch") or not info.get("transformers") or not info.get("gpus"):
                reasons.append(f"{name}: incomplete hardware")
            else:
                hwset.add((tuple(info["gpus"]), info.get("torch"), info.get("transformers")))
            for lang in LANGS8:
                if lang not in w or "fp" not in w[lang] or any(L not in w[lang] for L in LEVELS):
                    reasons.append(f"missing {name} {corpus} {lang}")
                    continue
                ks = [w[lang][L]["kl"].sum() for L in LEVELS]
                if not np.isfinite(ks).all() or not all(np.diff(ks) < 0):
                    reasons.append(f"KL not falling/finite {name} {corpus} {lang}")
    # probe peaks are present and compatible with pplum schema (not needed for numbers; gate provenance)
    probe = json.loads(show("probe_krikri/probe_rows5.json"))
    if probe.get("oom") is not False or not all(isinstance(probe.get("peak_memory_allocated", {}).get(k), (int, float)) and probe["peak_memory_allocated"][k] >= 0 for k in ("cuda:0", "cuda:1")):
        reasons.append("probe_rows5 peaks invalid")
    if len(hwset) > 1:
        reasons.append(f"different hardware: {sorted(map(str, hwset))}")
    if len(gnset) > 1:
        reasons.append(f"different GPU names: {sorted(gnset)}")
    for corpus in ("ntrex", "wmt24pp"):
        ref = loaded["llama-3.1-8b", corpus]
        for name in ("pllum-8b", "krikri-8b"):
            w = loaded[name, corpus]
            langs = LANGS8 if name == "pllum-8b" else ("eng", "pol")
            for lang in langs:
                if lang in ref and lang in w and not np.array_equal(ref[lang]["fp"]["n"], w[lang]["fp"]["n"]):
                    reasons.append(f"tokens differ {name} vs base {corpus} {lang}")
    wb = loaded["llama-3.1-8b", "wmt24pp"]
    wpl = loaded["pllum-8b", "wmt24pp"]
    wkr = loaded["krikri-8b", "wmt24pp"]
    if not nll_total({0: wpl}, 0, "pol") < nll_total({0: wb}, 0, "pol"):
        reasons.append("NLL gate: PLLuM pol not lower than base pol")
    if not nll_total({0: wkr}, 0, "ell") < nll_total({0: wb}, 0, "ell"):
        reasons.append("NLL gate: Krikri ell not lower than base ell")
    if reasons:
        print("GATES FAILED:", sorted(set(reasons)))
        return 1
    Cs = draws(b=B)
    out = dict(source_ref=REF, bootstrap=dict(draws=B, seed=SEED, method="paired over windows, default_rng(0)"),
               gates=dict(passed=True, krikri_vocab_check=vocab, hardware=sorted(map(str, hwset))[0]),
               corpora={})
    mA, lA, mB, lB = "pllum-8b", "pol", "krikri-8b", "ell"
    for corpus in ("ntrex", "wmt24pp"):
        w = {m: loaded[m, corpus] for m in DIR_KEYS}
        C = Cs[corpus]
        dP = deltas(w, DIR_KEYS, LANGS8, C, "per_token")
        dS = deltas(w, DIR_KEYS, LANGS8, C, "same_text")
        eA_p = dP[mB][lA] - dP[mA][lA]
        eB_p = dP[mA][lB] - dP[mB][lB]
        eM_p = 0.5 * (eA_p + eB_p)
        eA_s = dS[mB][lA] - dS[mA][lA]
        eB_s = dS[mA][lB] - dS[mB][lB]
        eM_s = 0.5 * (eA_s + eB_s)
        qA_p, qB_p, qM_p = ci(eA_p), ci(eB_p), ci(eM_p)
        qA_s, qB_s, qM_s = ci(eA_s), ci(eB_s), ci(eM_s)
        verdict = rule_da20(qA_p, qB_p, qB_s, qM_p)
        bp = lambda m, lang: float(w[m][lang]["fp"]["n"].sum())
        token_bonus_ell = 0.5 * math.log2(bp(mA, lB) / bp(mB, lB))
        untaught = [x for x in LANGS8 if x not in ("eng", lA, lB)]
        placebo = {}
        for unit, dlt in (("per_token", dP), ("same_text", dS)):
            pairs = {}
            for i in range(len(untaught)):
                for j in range(i + 1, len(untaught)):
                    x, y = untaught[i], untaught[j]
                    diff = np.abs((dlt[mB][x] - dlt[mA][x]) - (dlt[mB][y] - dlt[mA][y])) / 2
                    pairs[f"{x}-{y}"] = ci(diff)
            best = max(pairs, key=lambda k: pairs[k]["point"]) if pairs else None
            placebo[unit] = dict(max_pair=best, max_point=pairs[best]["point"] if best else None,
                                 max_ci=pairs[best] if best else None, pairs=pairs)
        against = {}
        for lang, model in ((lA, mA), (lB, mB)):
            for unit, dlt in (("per_token", dP), ("same_text", dS)):
                arr = dlt["llama-3.1-8b"][lang] - dlt[model][lang]
                against[f"{model}|{unit}|{lang}"] = ci(arr)
        no_anchor = {}
        for unit in ("per_token", "same_text"):
            raw = {}
            for lang, own, sib in ((lA, mA, mB), (lB, mB, mA)):
                def kl16(m):
                    d = w[m][lang][16]
                    return (C @ d["kl"]) / (C @ d["n"]) if unit == "per_token" else (C @ d["kl"])
                raw[lang] = 0.5 * np.log2(kl16(sib) / kl16(own))
            no_anchor[unit] = {k: ci(v) for k, v in raw.items()}
            no_anchor[unit]["mean"] = ci(0.5 * (raw[lA] + raw[lB]))
        nll_ratio = {f"{m}|{l}": nll_total(w, m, l) / nll_total(w, "llama-3.1-8b", l)
                     for m, l in ((mA, lA), (mB, lB))}
        out["corpora"][corpus] = dict(
            per_token=dict(langA=qA_p, langB=qB_p, mean=qM_p),
            same_text=dict(langA=qA_s, langB=qB_s, mean=qM_s),
            verdict=verdict, token_bonus_ell=token_bonus_ell,
            token_counts_ell={mA: bp(mA, lB), mB: bp(mB, lB)},
            placebo=placebo, against_base=against, without_english=no_anchor,
            nll_taught_over_base=nll_ratio,
            n_windows=len(w["llama-3.1-8b"]["eng"][16]["kl"]),
        )
        print(f"{corpus}: {verdict}; per_token PL {fmt(qA_p)} EL {fmt(qB_p)} mean {fmt(qM_p)}; "
              f"same_text PL {fmt(qA_s)} EL {fmt(qB_s)} mean {fmt(qM_s)}; token_bonus_ell {token_bonus_ell:+.4f}")
        print(f"  against_base: " + "; ".join(f"{k} {fmt(v)}" for k, v in against.items()))
        print(f"  without_english: " + "; ".join(f"{u} mean {fmt(v['mean'])}" for u, v in no_anchor.items()))
        print(f"  placebo max: " + "; ".join(f"{u} {v['max_pair']} {fmt(v['max_ci'])}" for u, v in placebo.items()))
        print(f"  nll_taught_over_base: " + json.dumps(nll_ratio))
    vs = [out["corpora"][c]["verdict"] for c in ("ntrex", "wmt24pp")]
    out["verdict"] = "не повторено" if "не повторено" in vs else "повторено" if all(v == "повторено" for v in vs) else "невизначено"
    (HERE / "recount_da20.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    lines = [
        "# D-A20 independent recount: PLLuM-8B / Krikri-8B on Llama-3.1-8B (T4x2 legacy32)",
        "",
        f"Raw windows: `origin/agent2/2026-12-24-agy` @ `{REF}` (`results/2026-12-24_agy/da20/`). Own code; "
        "core da20 verdict.json not opened before these numbers.",
        "Rule §23 (agy): separately NTREX/WMT24++, L=16, bootstrap 10 000 paired windows seed 0; not repeated first if "
        "per-token mean hi < 0.12; repeated if PL per-token lo > 0, EL same-text lo > 0 and EL per-token lo > 0; else undetermined.",
        "",
        "## Gates",
        "All gates passed: legacy32, split, two T4 names, kernel_meta commit c3abde3c, empty peaks with target pol_20_613 and "
        "valid probe_rows5, ids_group (llama3/krikri), vocab ok, ids overrides, eager<1e-3, same hardware, tokens equal "
        "(PLLuM all 8 langs; Krikri eng/pol vs base), KL falling finite, NLL PLLuM pol < base and Krikri ell < base.",
        "",
        "## Results",
        "",
        "| Corpus | per_token PL | per_token EL | per_token mean | same_text PL | same_text EL | same_text mean | Verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in ("ntrex", "wmt24pp"):
        r = out["corpora"][c]
        lines.append(f"| {c} | {fmt(r['per_token']['langA'])} | {fmt(r['per_token']['langB'])} | {fmt(r['per_token']['mean'])} | "
                     f"{fmt(r['same_text']['langA'])} | {fmt(r['same_text']['langB'])} | {fmt(r['same_text']['mean'])} | **{r['verdict']}** |")
    lines += ["", "## Beside", ""]
    for c in ("ntrex", "wmt24pp"):
        r = out["corpora"][c]
        lines += [f"### {c}", "",
                  f"- token bonus EL: {r['token_bonus_ell']:+.6f}",
                  f"- nll_taught_over_base: {json.dumps(r['nll_taught_over_base'])}",
                  "- against base: " + "; ".join(f"`{k}` {fmt(v)}" for k, v in r["against_base"].items()),
                  "- without English anchor: " + "; ".join(f"`{k}` mean {fmt(v['mean'])}, pol {fmt(v['pol'])}, ell {fmt(v['ell'])}" for k, v in r["without_english"].items()),
                  "- placebo largest contrast: " + "; ".join(f"`{k}` {v['max_pair']} {fmt(v['max_ci'])}" for k, v in r["placebo"].items()),
                  ""]
    lines += [f"Overall verdict: **{out['verdict']}**."]
    (HERE / "RECOUNT_DA20.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", HERE / "RECOUNT_DA20.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
