#!/usr/bin/env python3
"""D-A20: fifth sibling pair PLLuM-8B (PL) / Krikri-8B (EL) on Llama-3.1-8B, T4x2 --split legacy32.

Rules: PLAN.md section 23 and section 25, agy DA17_DA19_DA20_REVIEW.md (before data).
Commands: measure, memory-probe, verdict, selftest.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts"))
import bits_da16 as D16  # noqa: E402
import bits_da18_da19 as D18  # noqa: E402

SEED = 0
B = 10000
LEVELS = (8, 11, 16, 23, 32, 64)
LANGS8 = ("eng", "ukr", "bul", "pol", "deu", "ces", "tur", "ell")
MODELS = {
    "llama-3.1-8b": "llama3",
    "pllum-8b": "llama3",
    "krikri-8b": "krikri",
}
DIR_KEYS = ("llama-3.1-8b", "pllum-8b", "krikri-8b")
TARGET_IDS_DIR = ROOT / "results/2026-12-22_support/wmt24pp/ids"


def longest_krikri_wmt():
    """(lang, window, tokens) of the longest wmt24pp_krikri_*.ids window, or None."""
    best = None
    for p in sorted(TARGET_IDS_DIR.glob("wmt24pp_krikri_*.ids")):
        lang = p.stem.split("_")[-1]
        for wi, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
            n = len(line.split())
            if best is None or n > best[2]:
                best = (lang, wi, n)
    return best


def measure_cmd(a):
    corpora = D16.parse_corpora(a.corpora)
    schemes = [x for x in (a.schemes or "u8,u11,u16,u23,u32,u64").split(",") if x]
    group = a.ids_group or MODELS.get(a.run_name)
    assert group is not None, f"unknown D-A20 model {a.run_name}; pass --ids-group"
    target = longest_krikri_wmt()
    D16.measure_model(a.model_dir, a.out, a.run_name, corpora, schemes, stage="cache", device=a.device,
                      regime="legacy32", threads=a.threads, eager_windows=a.eager_windows,
                      rot_pre=a.rot_pre, rot_seed=a.rot_seed, ids_group=group, rows=a.rows,
                      split=a.split, peak_target=target, log=print)


def memory_probe_cmd(a):
    import torch
    import bits_measure as BM
    target = longest_krikri_wmt()
    assert target is not None, "no wmt24pp_krikri_*.ids committed"
    lang, wi, ntok = target
    group = a.ids_group or MODELS.get(a.run_name) or "krikri"
    seqs, off = BM.read_ids("wmt24pp", group, lang, 0)
    seq = seqs[wi]
    schemes = [f"u{L}" for L in LEVELS]
    bs = D16.batch_schemes_for_rows(a.rows)
    rows = ["fp"] + schemes[:bs]
    on_cuda = str(a.device).startswith("cuda") and torch.cuda.is_available()
    try:
        runner = BM.HFRunner(a.model_dir, device=a.device, dtype="legacy32", threads=a.threads or None,
                             device_map="balanced" if a.split else None, local_files_only=True, log=print)
        meter = BM.Meter(runner, 64)
        if on_cuda:
            for gi in range(torch.cuda.device_count()):
                torch.cuda.reset_peak_memory_stats(gi)
        with torch.no_grad():
            meter.window(seq, rows, BM.MainHook(rows, runner.device))
        peaks = ({f"cuda:{gi}": int(torch.cuda.max_memory_allocated(gi))
                  for gi in range(torch.cuda.device_count())} if on_cuda else {})
        gpus = ([torch.cuda.get_device_name(gi) for gi in range(torch.cuda.device_count())] if on_cuda else [str(a.device)])
        res = dict(oom=False, window=f"wmt24pp_krikri_{lang}_{wi}", tokens=len(seq), tokens_ids_meta=ntok,
                   rows=a.rows, batch_rows=len(rows), split=bool(a.split), gpu_names=gpus,
                   peak_memory_allocated=peaks,
                   peak_gb={k: round(v / 1e9, 3) for k, v in peaks.items()}, device=a.device)
    except torch.cuda.OutOfMemoryError as e:
        res = dict(oom=True, window=f"wmt24pp_krikri_{lang}_{wi}", tokens=len(seq), rows=a.rows,
                   split=bool(a.split), error=str(e)[:300])
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


# ---------------------------------------------------------------- analysis
def corpus_draws(b=B, seed=SEED):
    rng = np.random.default_rng(seed)
    def one():
        idx = rng.integers(0, 32, (b, 32))
        C = np.zeros((b + 1, 32), dtype=float)
        C[0] = 1.0
        np.add.at(C, (np.repeat(np.arange(1, b + 1), 32), idx.ravel()), 1.0)
        return C
    one()
    return dict(ntrex=one(), wmt24pp=one())


def deltas(w, models, langs, C, unit="per_token"):
    """{model: {lang: [1+B] delta}}; unit per_token divides by n, same_text uses total KL over windows."""
    out = {m: {} for m in models}
    for m in models:
        en = w[m]["eng"]["u16"]
        if unit == "per_token":
            target = (C @ en["kl"]) / (C @ en["n"])
            denom = lambda d: C @ d["n"]
        else:
            target = C @ en["kl"]
            denom = lambda d: 1.0
        for lang in langs:
            curves = {}
            for L in LEVELS:
                d = w[m][lang][f"u{L}"]
                curves[L] = (C @ d["kl"]) / denom(d)
            out[m][lang] = D16.delta_from_curves(curves, target=target, levels=LEVELS, clip=(-1.0, 2.0))
    return out


def ci(arr):
    return D16.ci(arr)


def da20_rule(qA_per, qB_per, qB_same, qM_per):
    """Rule from agy D-A20 review: not repeated first on per-token mean; repeated only if PL per-token
    and EL both same-text and per-token lower bounds are > 0; otherwise undetermined."""
    if qM_per["hi"] is not None and qM_per["hi"] < 0.12:
        return "не повторено"
    if qA_per["lo"] is not None and qA_per["lo"] > 0 and qB_per["lo"] is not None and qB_per["lo"] > 0 \
            and qB_same["lo"] is not None and qB_same["lo"] > 0:
        return "повторено"
    return "невизначено"


def nll_total(w, model, lang):
    return float(-w[model][lang]["fp"]["lp"].sum())


def verdict_da20(dirs: dict, b=B, log=print):
    reasons = []
    if set(dirs.keys()) != set(DIR_KEYS):
        return dict(gates=dict(passed=False, reasons=[f"dirs keys must be {list(DIR_KEYS)}, got {sorted(dirs)}"]))
    loaded, metas = {}, {}
    hwset, gpunames = set(), set()
    for corpus in ("ntrex", "wmt24pp"):
        for name in DIR_KEYS:
            d = dirs[name]
            try:
                m = D18.load_meta(d)
                w = D18.load_measure_dir(d, corpus)
            except Exception as e:
                reasons.append(f"{name}/{corpus}: cannot load ({e})")
                continue
            metas.setdefault(name, m)
            loaded[name, corpus] = w
            if m.get("regime") != "legacy32":
                reasons.append(f"{name}: regime {m.get('regime')} != legacy32")
            if not m.get("split"):
                reasons.append(f"{name}: split is not true")
            gn = m.get("gpu_names") or []
            if len(gn) != 2:
                reasons.append(f"{name}: expected two GPU names, got {gn}")
            else:
                gpunames.add(tuple(gn))
            peaks = m.get("peak_memory_allocated") or {}
            if not all(k in peaks and peaks[k] is not None and peaks[k] >= 0 for k in ("cuda:0", "cuda:1")):
                reasons.append(f"{name}: missing per-GPU peak_memory_allocated cuda:0/cuda:1")
            if not m.get("peak_memory_target_window"):
                reasons.append(f"{name}: missing peak_memory_target_window")
            if m.get("ids_group") != MODELS[name]:
                reasons.append(f"{name}: ids_group {m.get('ids_group')} != {MODELS[name]}")
            eg = D18.meta_eager(m)
            if eg is None:
                reasons.append(f"{name}: eager gate missing")
            elif eg >= 1e-3:
                reasons.append(f"{name}: eager gate {eg}")
            hw = D18.meta_hw(m)
            if any(x is None for x in hw[2:4]) or not hw[0]:
                reasons.append(f"{name}: incomplete hardware meta")
            else:
                hwset.add(hw)
            for lang in LANGS8:
                if lang not in w or "fp" not in w[lang] or "u16" not in w[lang]:
                    reasons.append(f"missing {name} {corpus} {lang}")
                    continue
                if any(f"u{L}" not in w[lang] for L in LEVELS):
                    reasons.append(f"missing scheme {name} {corpus} {lang}")
                    continue
                if any(len(w[lang][f"u{L}"]["kl"]) != 32 for L in LEVELS):
                    reasons.append(f"not 32 windows {name} {corpus} {lang}")
                ks = [w[lang][f"u{L}"]["kl"].sum() for L in LEVELS]
                if not all(np.diff(ks) < 0):
                    reasons.append(f"KL not falling {name} {corpus} {lang}")
                if not np.isfinite(ks).all():
                    reasons.append(f"non-finite KL {name} {corpus} {lang}")
    # PLLuM and base share the tokenizer: their tokens must match
    for corpus in ("ntrex", "wmt24pp"):
        ref = loaded.get(("llama-3.1-8b", corpus))
        if ref is not None:
            for name in ("pllum-8b",):
                w = loaded.get((name, corpus))
                if w is None:
                    continue
                for lang in LANGS8:
                    if lang in ref and lang in w and "fp" in ref[lang] and "fp" in w[lang] and \
                            not np.array_equal(ref[lang]["fp"]["n"], w[lang]["fp"]["n"]):
                        reasons.append(f"tokens differ {name} vs base {corpus} {lang}")
    if len(hwset) > 1:
        reasons.append(f"different hardware across models: {sorted(map(str, hwset))}")
    if len(gpunames) > 1:
        reasons.append(f"different GPU names across models: {sorted(gpunames)}")
    # committed krikri WMT ids must exist and have metadata sha256
    meta_w = json.loads((TARGET_IDS_DIR.parent / "ids_meta.json").read_text(encoding="utf-8"))
    gm = meta_w.get("groups", {}).get("krikri")
    if not gm:
        reasons.append("wmt24pp krikri ids group missing in ids_meta.json")
    else:
        for lang in LANGS8:
            fn = f"wmt24pp_krikri_{lang}.ids"
            fp = TARGET_IDS_DIR / fn
            if not fp.exists() or fn not in gm.get("files", {}):
                reasons.append(f"missing committed krikri WMT ids {fn}")
            elif D16.nll_corpus is None:  # pragma: no cover
                pass
    # NLL gate on WMT24++: taught language lower than the base
    req = (("llama-3.1-8b", "wmt24pp") in loaded and ("pllum-8b", "wmt24pp") in loaded and
           ("krikri-8b", "wmt24pp") in loaded and all(l in loaded[m, "wmt24pp"] for m in DIR_KEYS
                                                   for l in ("eng", "pol", "ell")))
    if not req:
        reasons.append("missing WMT24++ data for NLL gate")
    else:
        b_ = loaded["llama-3.1-8b", "wmt24pp"]
        pl = loaded["pllum-8b", "wmt24pp"]
        kr = loaded["krikri-8b", "wmt24pp"]
        if not nll_total({0: pl}, 0, "pol") < nll_total({0: b_}, 0, "pol"):
            reasons.append("NLL gate: PLLuM pol not lower than base pol")
        if not nll_total({0: kr}, 0, "ell") < nll_total({0: b_}, 0, "ell"):
            reasons.append("NLL gate: Krikri ell not lower than base ell")
    if reasons:
        log("D-A20 GATES FAILED:", reasons)
        return dict(gates=dict(passed=False, reasons=sorted(set(reasons))))
    out = dict(gates=dict(passed=True, reasons=[]), corpora={}, b=b)
    Cs = corpus_draws(b)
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
        rule = da20_rule(qA_p, qB_p, qB_s, qM_p)
        # token bonus for Greek: 0.5 log2(n_PLLuM / n_Krikri), positive when Krikri uses fewer tokens
        bp = lambda m, lang: float(w[m][lang]["fp"]["n"].sum())
        token_bonus_ell = 0.5 * math.log2(bp(mA, lB) / bp(mB, lB))
        # untaught non-English placebo among the 5 remaining languages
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
        # descriptive against base
        against = {}
        for lang, model in ((lA, mA), (lB, mB)):
            for unit, dlt in (("per_token", dP), ("same_text", dS)):
                arr = dlt["llama-3.1-8b"][lang] - dlt[model][lang]
                against[f"{model}|{unit}|{lang}"] = ci(arr)
        # no-anchor 0.5 log2 KL ratio at u16
        no_anchor = {}
        for unit in ("per_token", "same_text"):
            raw = {}
            for lang, own, sib in ((lA, mA, mB), (lB, mB, mA)):
                def kl16(m):
                    d = w[m][lang]["u16"]
                    return (C @ d["kl"]) / (C @ d["n"]) if unit == "per_token" else (C @ d["kl"])
                raw[lang] = 0.5 * np.log2(kl16(sib) / kl16(own))
            no_anchor[unit] = {k: ci(v) for k, v in raw.items()}
            no_anchor[unit]["mean"] = ci(0.5 * (raw[lA] + raw[lB]))
        out["corpora"][corpus] = dict(
            per_token=dict(langA=qA_p, langB=qB_p, mean=qM_p),
            same_text=dict(langA=qA_s, langB=qB_s, mean=qM_s),
            verdict=rule, token_bonus_ell=token_bonus_ell,
            token_counts_ell={mA: bp(mA, lB), mB: bp(mB, lB)},
            placebo=placebo, against_base=against, without_english=no_anchor,
            nll_taught_over_base={f"{m}|{l}": nll_total(w, m, l) / nll_total(w, "llama-3.1-8b", l)
                                  for m, l in ((mA, lA), (mB, lB))},
            gpu_names=sorted(gpunames), peak_memory_allocated={m: metas[m].get("peak_memory_allocated") for m in DIR_KEYS},
        )
        log("D-A20 note: NTREX PLLuM-8B already appeared in D2; D-A20 measures all three models anew on T4x2")
        log(f"D-A20 {corpus}: {rule}; per_token mean {qM_p['point']:+.3f} [{qM_p['lo']:+.3f},{qM_p['hi']:+.3f}] "
            f"PL {qA_p['point']:+.3f} EL {qB_p['point']:+.3f}; same_text mean {qM_s['point']:+.3f} "
            f"EL {qB_s['point']:+.3f}; token_bonus_ell {token_bonus_ell:+.3f}")
    vs = [out["corpora"][c]["verdict"] for c in ("ntrex", "wmt24pp")]
    if any(v == "не повторено" for v in vs):
        out["verdict"] = "не повторено"
    elif all(v == "повторено" for v in vs):
        out["verdict"] = "повторено"
    else:
        out["verdict"] = "невизначено"
    out["label"] = "CPT, ~110B Greek / ~30B Polish, Llama-3.1-8B"
    out["note"] = "NTREX PLLuM-8B already appeared in D2 (+0.57); D-A20 is a new measurement on T4x2 all three models"
    return out


# ---------------------------------------------------------------- selftest
def _write_windows(path, scale_by, n_by=None, nw=32, n=200):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_by = n_by or {}
    with open(path, "w", encoding="utf-8") as f:
        f.write("corpus,lang,scheme,window,n,kl_sum,lp_fp_sum,p2_sum\n")
        for corpus in ("ntrex", "wmt24pp"):
            for lang in LANGS8:
                nn = n_by.get((corpus, lang), n)
                for wi in range(nw):
                    lp = -2.0 * nn
                    f.write(f"{corpus},{lang},fp,{wi},{nn},0,{lp:.6f},{0.3*nn:.6f}\n")
                    for L in LEVELS:
                        delta_val = scale_by.get((corpus, lang), 0.0)
                        scale = 2.0 ** (2.0 * delta_val)
                        k = math.exp(-2.0 * (math.log2(L) - 4.0)) * scale
                        f.write(f"{corpus},{lang},u{L},{wi},{nn},{k*nn:.8f},{lp:.6f},{0.3*nn:.6f}\n")


def _meta(d, gpu_names=("NVIDIA T4", "NVIDIA T4"), split=True, peak=True, eager=1e-5, ids_group="llama3"):
    d = pathlib.Path(d)
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps(dict(
        regime="legacy32", split=split, gpu_names=list(gpu_names), gpu_name=gpu_names[0],
        peak_memory_target_window="wmt24pp_krikri_ell_8",
        peak_memory_allocated={"cuda:0": 9_000_000_000, "cuda:1": 8_500_000_000} if peak else {},
        eager_max_abs_dlp=eager, ids_group=ids_group,
        info=dict(gpus=list(gpu_names), device="cuda", torch="2.8", transformers="5.14.1"),
        model_dir=str(d / "model"))))


def selftest():
    import tempfile
    ok = True
    checks = []

    def rec(name, cond, info=""):
        nonlocal ok
        checks.append(dict(name=name, ok=bool(cond), info=str(info)))
        print(f"selftest {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)
        ok = ok and bool(cond)

    def q(lo, hi):
        return dict(point=(lo + hi) / 2, lo=float(lo), hi=float(hi))
    rec("rule_not_repeated_first", da20_rule(q(0.2, 0.4), q(0.2, 0.4), q(0.2, 0.4), q(-0.05, 0.11)) == "не повторено")
    rec("rule_large_same_text_bonus_still_not_repeated",
        da20_rule(q(0.2, 0.4), q(0.2, 0.4), q(1.0, 1.5), q(-0.05, 0.11)) == "не повторено")
    rec("rule_repeated_three_conditions", da20_rule(q(0.1, 0.3), q(0.1, 0.3), q(0.05, 0.2), q(0.1, 0.4)) == "повторено")
    rec("rule_el_same_text_not_positive", da20_rule(q(0.1, 0.3), q(0.1, 0.3), q(-0.01, 0.2), q(0.1, 0.4)) == "невизначено")
    rec("rule_el_per_token_not_positive", da20_rule(q(0.1, 0.3), q(-0.01, 0.2), q(0.1, 0.3), q(0.1, 0.4)) == "невизначено")
    rec("rule_pl_not_positive", da20_rule(q(-0.01, 0.2), q(0.1, 0.3), q(0.1, 0.3), q(0.1, 0.4)) == "невизначено")
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        dirs = {}
        for name in DIR_KEYS:
            d = dirs[name] = td / name
            _meta(d, ids_group=MODELS[name])
        # synthetic: PLLuM cheaper on PL by 0.2; Krikri cheaper on EL by 0.2 in per_token;
        # use different n for ell so same_text differs but stays positive lower bound
        def write_all(scale_override=None, n_by=None):
            for corpus in ("ntrex", "wmt24pp"):
                for name in DIR_KEYS:
                    sc = {}
                    for lang in LANGS8:
                        # delta_target for each model/lang: PLLuM pol 0.5, Krikri pol 0.9; PLLuM ell 0.9, Krikri ell 0.5
                        if name == "pllum-8b" and lang == "pol":
                            dv = 0.5
                        elif name == "krikri-8b" and lang == "pol":
                            dv = 0.9
                        elif name == "pllum-8b" and lang == "ell":
                            dv = 0.9
                        elif name == "krikri-8b" and lang == "ell":
                            dv = 0.5
                        else:
                            dv = 0.2
                        sc[(corpus, lang)] = dv
                    if scale_override:
                        sc.update(scale_override.get((name, corpus), {}))
                    w = D16.LANGS8
                    _write_windows(dir_path := (dirs[name] / "windows.csv"), sc, n_by=n_by)
                    # file contains both corpora; rewrite per model one time is fine
        # simpler: each model writes both corpora in one file
        for name in DIR_KEYS:
            sc = {}
            for corpus in ("ntrex", "wmt24pp"):
                for lang in LANGS8:
                    if name == "pllum-8b" and lang == "pol": dv = 0.5
                    elif name == "krikri-8b" and lang == "pol": dv = 0.9
                    elif name == "pllum-8b" and lang == "ell": dv = 0.9
                    elif name == "krikri-8b" and lang == "ell": dv = 0.5
                    else: dv = 0.2
                    sc[(corpus, lang)] = dv
            nb = {(c, "ell"): (150 if name == "krikri-8b" else 200) for c in ("ntrex", "wmt24pp")}
            _write_windows(dirs[name] / "windows.csv", sc, n_by=nb)
        # NLL gate needs taught lower than base on wmt24pp: set lp sums accordingly in files? current equal -> gate fails;
        # gate-first test first!
        res_fail = verdict_da20(dirs, b=50, log=lambda *x: None)
        rec("gate_nll_equal_fails_no_numbers", not res_fail["gates"]["passed"] and "corpora" not in res_fail,
            res_fail["gates"]["reasons"][:1])
        # rewrite with lower lp for taught languages to pass NLL gate
        for name in DIR_KEYS:
            sc = {}
            for corpus in ("ntrex", "wmt24pp"):
                for lang in LANGS8:
                    if name == "pllum-8b" and lang == "pol": dv = 0.5
                    elif name == "krikri-8b" and lang == "pol": dv = 0.9
                    elif name == "pllum-8b" and lang == "ell": dv = 0.9
                    elif name == "krikri-8b" and lang == "ell": dv = 0.5
                    else: dv = 0.2
                    sc[(corpus, lang)] = dv
            nb = {(c, "ell"): (150 if name == "krikri-8b" else 200) for c in ("ntrex", "wmt24pp")}
            _write_windows(dirs[name] / "windows.csv", sc, n_by=nb)
            # edit lp_fp_sum in CSV for taught lang on wmt24pp
            p = dirs[name] / "windows.csv"
            lines = p.read_text().splitlines()
            out = [lines[0]]
            for line in lines[1:]:
                parts = line.split(",")
                if parts[0] == "wmt24pp" and ((name == "pllum-8b" and parts[1] == "pol") or (name == "krikri-8b" and parts[1] == "ell")):
                    parts[6] = f"{float(parts[6]) * 0.9:.6f}"
                out.append(",".join(parts))
            p.write_text("\n".join(out) + "\n")
        _meta(dirs["pllum-8b"], ids_group=MODELS["pllum-8b"])
        res = verdict_da20(dirs, b=50, log=lambda *x: None)
        rec("synthetic_gates_pass", res["gates"]["passed"], res["gates"]["reasons"][:2])
        rec("synthetic_repeated", res.get("verdict") == "повторено",
            res.get("verdict"))
        rec("synthetic_token_bonus_positive",
            res["corpora"]["ntrex"]["token_bonus_ell"] > 0, res["corpora"]["ntrex"]["token_bonus_ell"])
        # corrupt split/gpu/peak/eager gates
        m = json.loads((dirs["krikri-8b"] / "meta.json").read_text())
        m["split"] = False; (dirs["krikri-8b"] / "meta.json").write_text(json.dumps(m))
        r1 = verdict_da20(dirs, b=10, log=lambda *x: None)
        rec("split_gate_caught", not r1["gates"]["passed"] and any("split" in x for x in r1["gates"]["reasons"]), r1["gates"]["reasons"][:1])
        _meta(dirs["krikri-8b"], ids_group=MODELS["krikri-8b"])
        m = json.loads((dirs["krikri-8b"] / "meta.json").read_text()); m["peak_memory_allocated"] = {}
        (dirs["krikri-8b"] / "meta.json").write_text(json.dumps(m))
        r2 = verdict_da20(dirs, b=10, log=lambda *x: None)
        rec("peak_gate_caught", not r2["gates"]["passed"] and any("peak" in x for x in r2["gates"]["reasons"]), r2["gates"]["reasons"][:1])
        # committed krikri WMT ids check
        wm = json.loads((TARGET_IDS_DIR.parent / "ids_meta.json").read_text())
        rec("krikri_wmt_ids_committed", "krikri" in wm["groups"] and
            all(f"wmt24pp_krikri_{l}.ids" in wm["groups"]["krikri"]["files"] for l in LANGS8) and
            (TARGET_IDS_DIR / "wmt24pp_krikri_eng.ids").read_bytes() ==
            (TARGET_IDS_DIR / "wmt24pp_llama3_eng.ids").read_bytes(), "")
        # measure_model smoke test on CPU: meta carries split, gpu names and the target-window peak fields
        import torch, transformers as tf
        import bits_measure as BM
        torch.manual_seed(0)
        cfg = tf.LlamaConfig(vocab_size=64, hidden_size=64, intermediate_size=96, num_hidden_layers=1,
                             num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                             bos_token_id=1, eos_token_id=2, pad_token_id=0, head_dim=32)
        md = tf.LlamaForCausalLM(cfg).float().eval()
        mdir = td / "tiny_model"; md.save_pretrained(str(mdir))
        orig_read = BM.read_ids
        BM.read_ids = lambda corpus, group, lang, limit: ([[1, 5, 6, 7, 8, 9, 10]], 0)
        try:
            meta = D16.measure_model(mdir, td / "tiny_measure", "pllum-8b", {"ntrex": ["eng"]}, ["u16"], device="cpu",
                                     regime="legacy32", eager_windows=0, ids_group="llama3", rows=2, split=False,
                                     peak_target=("ntrex", "eng", 0), log=lambda *x: None)
        finally:
            BM.read_ids = orig_read
        rec("measure_meta_fields", meta.get("split") is False and meta.get("gpu_names") == ["cpu"] and
            meta.get("peak_memory_target_window") == "ntrex_eng_0" and "peak_memory_allocated" in meta and
            meta.get("rows_per_batch") == 2, {k: meta.get(k) for k in ("split", "gpu_names", "peak_memory_target_window", "peak_memory_allocated")})
    print(f"selftest RESULT: {'PASS' if ok else 'FAIL'} ({sum(c['ok'] for c in checks)}/{len(checks)} checks)")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    m = sub.add_parser("measure")
    m.add_argument("--model-dir", required=True); m.add_argument("--out", required=True); m.add_argument("--run-name", required=True)
    m.add_argument("--corpora", default="ntrex:eng,ukr,bul,pol,deu,ces,tur,ell;wmt24pp:eng,ukr,bul,pol,deu,ces,tur,ell")
    m.add_argument("--schemes", default="u8,u11,u16,u23,u32,u64")
    m.add_argument("--device", default="cuda"); m.add_argument("--threads", type=int, default=0)
    m.add_argument("--eager-windows", type=int, default=2); m.add_argument("--rot-pre", type=int, default=0); m.add_argument("--rot-seed", type=int, default=0)
    m.add_argument("--ids-group"); m.add_argument("--rows", type=int, default=2); m.add_argument("--split", action="store_true")
    mp = sub.add_parser("memory-probe")
    mp.add_argument("--model-dir", required=True); mp.add_argument("--run-name", default="krikri-8b")
    mp.add_argument("--device", default="cuda"); mp.add_argument("--threads", type=int, default=0)
    mp.add_argument("--ids-group"); mp.add_argument("--rows", type=int, default=2); mp.add_argument("--split", action="store_true")
    v = sub.add_parser("verdict")
    v.add_argument("--dirs", required=True, help="llama-3.1-8b=DIR,pllum-8b=DIR,krikri-8b=DIR")
    v.add_argument("--out", required=True); v.add_argument("--draws", type=int, default=B)
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest())
    elif a.cmd == "measure":
        measure_cmd(a)
    elif a.cmd == "memory-probe":
        memory_probe_cmd(a)
    elif a.cmd == "verdict":
        dirs = dict(x.split("=", 1) for x in a.dirs.split(","))
        res = verdict_da20(dirs, b=a.draws, log=print)
        pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
