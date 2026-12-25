#!/usr/bin/env python3
"""Independent D-A20 recount skeleton (PLLuM/Krikri on Llama-3.1-8B, T4x2). Synthetic CPU selftest only.

Own code; does not import scripts/bits_da20.py / bits_da16.py / bits_da18_da19.py. No real D-A20 data read.
"""
from __future__ import annotations
import argparse, csv, json, math, pathlib, sys
import numpy as np

LEVELS = (8, 11, 16, 23, 32, 64)
LANGS8 = ("eng", "ukr", "bul", "pol", "deu", "ces", "tur", "ell")
MODELS = {"llama-3.1-8b": "llama3", "pllum-8b": "llama3", "krikri-8b": "krikri"}
B, SEED = 10000, 0


def load_windows(d, corpus):
    p = pathlib.Path(d) / "windows.csv"
    rows = {}
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("corpus") != corpus or r.get("variant", "a") != "a":
                continue
            sch = r["scheme"]
            if sch == "fp":
                key = "fp"
            elif sch.startswith("u") and sch[1:].isdigit() and int(sch[1:]) in LEVELS:
                key = int(sch[1:])
            else:
                continue
            dct = rows.setdefault(r["lang"], {}).setdefault(key, {})
            dct[int(r["window"])] = (float(r["n"]), float(r.get("kl", r.get("kl_sum", 0.0))), float(r.get("lp_fp_sum", 0)))
    out = {}
    for lang, byL in rows.items():
        out[lang] = {}
        for key, byw in byL.items():
            ws = sorted(byw)
            out[lang][key] = dict(n=np.array([byw[w][0] for w in ws]), kl=np.array([byw[w][1] for w in ws]),
                                  lp=np.array([byw[w][2] for w in ws]), w=np.array(ws))
    return out

def draws(nw_wmt=32, b=B, seed=SEED):
    rng = np.random.default_rng(seed)
    def one(nw=32):
        idx = rng.integers(0, nw, (b, nw))
        C = np.zeros((b + 1, nw), dtype=float); C[0] = 1.0
        np.add.at(C, (np.repeat(np.arange(1, b + 1), nw), idx.ravel()), 1.0)
        return C
    one(32)
    return dict(ntrex=one(32), wmt24pp=one(nw_wmt))


def cross_delta(curves, target, clip=(-1.0, 2.0)):
    xs = np.log2(np.array(LEVELS, dtype=float))
    y = np.log(np.maximum(np.stack([curves[L] for L in LEVELS], -1), 1e-300))
    t = np.log(np.maximum(np.asarray(target, dtype=float), 1e-300))
    above = y > t[..., None]; n = len(LEVELS)
    last = np.where(above.any(-1), n - 1 - np.argmax(above[..., ::-1], -1), -1)
    i = np.clip(last, 0, n - 2)
    y0 = np.take_along_axis(y, i[..., None], -1)[..., 0]
    y1 = np.take_along_axis(y, i[..., None] + 1, -1)[..., 0]
    den = np.where(np.abs(y1 - y0) < 1e-300, 1e-300, y1 - y0)
    b = xs[i] + (t - y0) * (xs[i + 1] - xs[i]) / den
    d = b - 4.0
    d = np.where((b < xs[0] - 1) | (b > xs[-1] + 1), np.nan, d)
    return np.clip(d, clip[0], clip[1])


def ci(arr):
    arr = np.asarray(arr, float)
    good = arr[1:][np.isfinite(arr[1:])]
    return dict(point=float(arr[0]), lo=float(np.percentile(good, 2.5)), hi=float(np.percentile(good, 97.5)))


def deltas(w, models, langs, C, unit):
    out = {m: {} for m in models}
    for m in models:
        en = w[m]["eng"][16]
        target = (C @ en["kl"]) / (C @ en["n"]) if unit == "per_token" else C @ en["kl"]
        for lang in langs:
            curves = {}
            for L in LEVELS:
                d = w[m][lang][L]
                curves[L] = (C @ d["kl"]) / (C @ d["n"]) if unit == "per_token" else C @ d["kl"]
            out[m][lang] = cross_delta(curves, target)
    return out


def drop_window(w, wi):
    for lang, byL in w.items():
        for L, d in byL.items():
            for k in ("n", "kl", "lp", "w"):
                if len(d[k]) > wi:
                    d[k] = np.delete(d[k], wi)
    return w


def rule_da20(qA_per, qB_per, qB_same, qM_per):
    if qM_per["hi"] is not None and qM_per["hi"] < 0.12:
        return "не повторено"
    if qA_per["lo"] is not None and qA_per["lo"] > 0 and qB_per["lo"] is not None and qB_per["lo"] > 0 \
            and qB_same["lo"] is not None and qB_same["lo"] > 0:
        return "повторено"
    return "невизначено"


def nll_total(w, model, lang):
    return float(-w[model][lang]["fp"]["lp"].sum()) if "fp" in w[model][lang] else float(-w[model][lang][16]["lp"].sum())


def analyze(dirs, b=B, log=print):
    reasons = []
    if set(dirs) != set(MODELS):
        return dict(gates=dict(passed=False, reasons=["wrong dirs"]))
    loaded, metas = {}, {}
    hwset, gnset = set(), set()
    vocab = None
    for corpus in ("ntrex", "wmt24pp"):
        for name in MODELS:
            try:
                m = json.loads((pathlib.Path(dirs[name]) / "meta.json").read_text())
                w = load_windows(dirs[name], corpus)
            except Exception as e:
                reasons.append(f"{name}/{corpus}: {e}"); continue
            metas.setdefault(name, m); loaded[name, corpus] = w
            if m.get("regime") != "legacy32":
                reasons.append(f"{name}: regime != legacy32")
            if not m.get("split"):
                reasons.append(f"{name}: split is not true")
            gn = m.get("gpu_names") or []
            if len(gn) != 2:
                reasons.append(f"{name}: need two gpu_names")
            else:
                gnset.add(tuple(gn))
            peaks = m.get("peak_memory_allocated") or {}
            if not all(k in peaks for k in ("cuda:0", "cuda:1")):
                reasons.append(f"{name}: per-GPU peaks missing")
            if not m.get("peak_memory_target_window"):
                reasons.append(f"{name}: target window missing")
            if m.get("ids_group") != MODELS[name]:
                reasons.append(f"{name}: ids_group mismatch")
            if name == "krikri-8b":
                vocab = m.get("krikri_vocab_check")
                if vocab is None:
                    reasons.append("krikri vocab check missing")
                if m.get("ids_overrides") != {"wmt24pp_eng": "llama3", "wmt24pp_pol": "llama3"}:
                    reasons.append("krikri wmt ids override missing")
            if float(m.get("eager_max_abs_dlp", 1.0)) >= 1e-3:
                reasons.append(f"{name}: eager gate")
            info = m.get("info", {})
            if not info.get("torch") or not info.get("transformers") or not info.get("gpus"):
                reasons.append(f"{name}: incomplete hardware")
            else:
                hwset.add((tuple(info["gpus"]), info.get("torch"), info.get("transformers")))
            for lang in LANGS8:
                if lang not in w or 16 not in w[lang] or "fp" not in w[lang]:
                    reasons.append(f"missing {name} {corpus} {lang}"); continue
                if any(L not in w[lang] for L in LEVELS):
                    reasons.append(f"missing scheme {name} {corpus} {lang}"); continue
                ks = [w[lang][L]["kl"].sum() for L in LEVELS]
                if not np.isfinite(ks).all() or not all(np.diff(ks) < 0):
                    reasons.append(f"KL not falling {name} {corpus} {lang}")
    for corpus in ("ntrex", "wmt24pp"):
        ref = loaded.get(("llama-3.1-8b", corpus))
        if ref is None:
            continue
        for name in ("pllum-8b", "krikri-8b"):
            w = loaded.get((name, corpus))
            if w is None:
                continue
            langs = LANGS8 if name == "pllum-8b" else ("eng", "pol")
            for lang in langs:
                if lang in ref and lang in w and "fp" in ref[lang] and "fp" in w[lang]:
                    if not np.array_equal(ref[lang]["fp"]["n"], w[lang]["fp"]["n"]):
                        reasons.append(f"tokens differ {name} vs base {corpus} {lang}")
    if len(hwset) > 1:
        reasons.append("different hardware")
    if len(gnset) > 1:
        reasons.append("different GPU names")
    if not all(("llama-3.1-8b", "wmt24pp") in loaded and ("pllum-8b", "wmt24pp") in loaded and
               ("krikri-8b", "wmt24pp") in loaded for _ in [0]):
        reasons.append("missing WMT data for NLL gate")
    else:
        wb = loaded["llama-3.1-8b", "wmt24pp"]; wpl = loaded["pllum-8b", "wmt24pp"]; wkr = loaded["krikri-8b", "wmt24pp"]
        if not nll_total({0: wpl}, 0, "pol") < nll_total({0: wb}, 0, "pol"):
            reasons.append("NLL gate PLLuM pol")
        if not nll_total({0: wkr}, 0, "ell") < nll_total({0: wb}, 0, "ell"):
            reasons.append("NLL gate Krikri ell")
    if reasons:
        log("D-A20 GATES FAILED:", reasons)
        return dict(gates=dict(passed=False, reasons=sorted(set(reasons))))
    remove29 = not bool(vocab and vocab.get("ok"))
    if remove29:
        log("D-A20 vocab gate FAILED: removing wmt24pp pol window 29 in all three models")
        for m in MODELS:
            drop_window(loaded[m, "wmt24pp"], 29)
    Cs = draws(nw_wmt=(31 if remove29 else 32), b=b)
    out = dict(gates=dict(passed=True, reasons=[]), removed_wmt24pp_pol_window_29=bool(remove29), corpora={})
    mA, lA, mB, lB = "pllum-8b", "pol", "krikri-8b", "ell"
    for corpus in ("ntrex", "wmt24pp"):
        w = {m: loaded[m, corpus] for m in MODELS}
        C = Cs[corpus]
        dP = deltas(w, MODELS, LANGS8, C, "per_token")
        dS = deltas(w, MODELS, LANGS8, C, "same_text")
        eA_p = dP[mB][lA] - dP[mA][lA]
        eB_p = dP[mA][lB] - dP[mB][lB]
        eM_p = 0.5 * (eA_p + eB_p)
        eA_s = dS[mB][lA] - dS[mA][lA]
        eB_s = dS[mA][lB] - dS[mB][lB]
        eM_s = 0.5 * (eA_s + eB_s)
        qA_p, qB_p, qM_p = ci(eA_p), ci(eB_p), ci(eM_p)
        qA_s, qB_s, qM_s = ci(eA_s), ci(eB_s), ci(eM_s)
        verdict = rule_da20(qA_p, qB_p, qB_s, qM_p)
        untaught = [x for x in LANGS8 if x not in ("eng", lA, lB)]
        plac = {}
        for i in range(len(untaught)):
            for j in range(i + 1, len(untaught)):
                x, y = untaught[i], untaught[j]
                arr = np.abs((dP[mB][x] - dP[mA][x]) - (dP[mB][y] - dP[mA][y])) / 2
                plac[f"{x}-{y}"] = ci(arr)
        out["corpora"][corpus] = dict(per_token=dict(langA=qA_p, langB=qB_p, mean=qM_p),
                                      same_text=dict(langA=qA_s, langB=qB_s, mean=qM_s),
                                      verdict=verdict, placebo={"pairs": plac,
                                      "max_point": max(v["point"] for v in plac.values())},
                                      n_windows=len(w["llama-3.1-8b"]["eng"][16]["kl"]))
        log(f"D-A20 {corpus}: {verdict} per_token {qM_p['point']:+.3f} [{qM_p['lo']:+.3f},{qM_p['hi']:+.3f}]")
    vs = [out["corpora"][c]["verdict"] for c in ("ntrex", "wmt24pp")]
    out["verdict"] = "не повторено" if "не повторено" in vs else "повторено" if all(v == "повторено" for v in vs) else "невизначено"
    return out


def _w(path, scale=None, n_by=None, nll_by=None, nw=32):
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    scale = scale or {}; n_by = n_by or {}; nll_by = nll_by or {}
    with open(path, "w", encoding="utf-8") as f:
        f.write("corpus,lang,scheme,window,n,kl_sum,lp_fp_sum,p2_sum\n")
        for corpus in ("ntrex", "wmt24pp"):
            for lang in LANGS8:
                nn = n_by.get((corpus, lang), 200)
                for wi in range(nw):
                    lp = -2.0 * nn * nll_by.get((corpus, lang), 1.0)
                    f.write(f"{corpus},{lang},fp,{wi},{nn},0,{lp:.6f},{0.3*nn:.6f}\n")
                    for L in LEVELS:
                        dv = scale.get((corpus, lang), 0.2)
                        k = math.exp(-2.0 * (math.log2(L) - 4.0)) * 2.0 ** (2.0 * dv)
                        f.write(f"{corpus},{lang},u{L},{wi},{nn},{k*nn:.8f},{lp:.6f},{0.3*nn:.6f}\n")


def _meta(d, vocab_ok=True, split=True, peak=True, eager=1e-5, overrides=None, group="llama3"):
    d = pathlib.Path(d); d.mkdir(parents=True, exist_ok=True)
    p = dict(regime="legacy32", split=split, gpu_names=["NVIDIA T4", "NVIDIA T4"], gpu_name="NVIDIA T4",
             peak_memory_target_window="wmt24pp_krikri_ell_8",
             peak_memory_allocated={"cuda:0": 9_000_000_000, "cuda:1": 8_000_000_000} if peak else {},
             eager_max_abs_dlp=eager, ids_group=group,
             info=dict(gpus=["NVIDIA T4", "NVIDIA T4"], device="cuda", torch="t", transformers="f"))
    if group == "krikri":
        p["krikri_vocab_check"] = dict(ok=vocab_ok)
        p["ids_overrides"] = overrides if overrides is not None else {"wmt24pp_eng": "llama3", "wmt24pp_pol": "llama3"}
    (d / "meta.json").write_text(json.dumps(p))


def selftest():
    import tempfile
    ok = True; checks = []
    def rec(name, cond, info=""):
        nonlocal ok
        checks.append(dict(name=name, ok=bool(cond), info=str(info)))
        print(f"selftest {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)
        ok = ok and bool(cond)
    def q(lo, hi): return dict(point=(lo + hi) / 2, lo=float(lo), hi=float(hi))
    rec("rule_not_repeated_first", rule_da20(q(0.2, 0.4), q(0.2, 0.4), q(1.0, 1.5), q(-0.05, 0.11)) == "не повторено")
    rec("rule_repeated", rule_da20(q(0.1, 0.3), q(0.1, 0.3), q(0.05, 0.2), q(0.1, 0.4)) == "повторено")
    rec("rule_same_text_negative", rule_da20(q(0.1, 0.3), q(0.1, 0.3), q(-0.01, 0.2), q(0.1, 0.4)) == "невизначено")
    rec("rule_pl_negative", rule_da20(q(-0.01, 0.2), q(0.1, 0.3), q(0.1, 0.3), q(0.1, 0.4)) == "невизначено")
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td); dirs = {m: td / m for m in MODELS}
        for m in MODELS:
            _meta(dirs[m], group=MODELS[m], vocab_ok=True)
        def write_all(n_by=None, nll_by=None):
            for m in MODELS:
                sc = {}
                for corpus in ("ntrex", "wmt24pp"):
                    for lang in LANGS8:
                        if m == "pllum-8b" and lang == "pol": dv = 0.5
                        elif m == "krikri-8b" and lang == "pol": dv = 0.9
                        elif m == "pllum-8b" and lang == "ell": dv = 0.9
                        elif m == "krikri-8b" and lang == "ell": dv = 0.5
                        else: dv = 0.2
                        sc[(corpus, lang)] = dv
                _w(dirs[m] / "windows.csv", scale=sc, n_by=n_by, nll_by=nll_by)
        nb = {("ntrex", "ell"): 150, ("wmt24pp", "ell"): 150}
        write_all()
        _meta(dirs["krikri-8b"], group="krikri", vocab_ok=True)
        # NLL gate default equal -> fail no numbers
        r = analyze(dirs, b=20, log=lambda *x: None)
        rec("nll_gate_fails_no_numbers", not r["gates"]["passed"] and "corpora" not in r, r["gates"]["reasons"][:1])
        nll = {}
        for corpus in ("ntrex", "wmt24pp"):
            nll[(corpus, "pol")] = 0.9; nll[(corpus, "ell")] = 0.9
        # per-model nll differs by model: write separately
        for m in MODELS:
            sc = {}
            for corpus in ("ntrex", "wmt24pp"):
                for lang in LANGS8:
                    if m == "pllum-8b" and lang == "pol": dv = 0.5
                    elif m == "krikri-8b" and lang == "pol": dv = 0.9
                    elif m == "pllum-8b" and lang == "ell": dv = 0.9
                    elif m == "krikri-8b" and lang == "ell": dv = 0.5
                    else: dv = 0.2
                    sc[(corpus, lang)] = dv
            nb_m = nb
            # base n 200 all; krikri ell 150 (tokenizer differs); pllum/base same n
            nllm = {}
            if m == "pllum-8b": nllm[("wmt24pp", "pol")] = 0.9
            if m == "krikri-8b": nllm[("wmt24pp", "ell")] = 0.9
            _w(dirs[m] / "windows.csv", scale=sc, n_by=(nb_m if m != "krikri-8b" else {("ntrex", "ell"): 150, ("wmt24pp", "ell"): 150}), nll_by=nllm)
        r = analyze(dirs, b=30, log=lambda *x: None)
        rec("synthetic_pass", r["gates"]["passed"], r["gates"]["reasons"][:1])
        # token mismatch: krikri eng wrong n on ntrex -> gate fail
        _w(dirs["krikri-8b"] / "windows.csv", n_by={("ntrex", "eng"): 151, ("ntrex", "ell"): 150, ("wmt24pp", "ell"): 150},
           nll_by={("wmt24pp", "ell"): 0.9})
        r = analyze(dirs, b=10, log=lambda *x: None)
        rec("token_mismatch_caught", not r["gates"]["passed"] and any("tokens differ" in x for x in r["gates"]["reasons"]), r["gates"]["reasons"][:1])
        # restore krikri ell shorter only
        nb_k = {("ntrex", "ell"): 150, ("wmt24pp", "ell"): 150}
        sc_k = {}
        for c in ("ntrex", "wmt24pp"):
            for l in LANGS8:
                sc_k[(c, l)] = 0.5 if l == "ell" else (0.9 if l == "pol" else 0.2)
        _w(dirs["krikri-8b"] / "windows.csv", scale=sc_k, n_by=nb_k, nll_by={("wmt24pp", "ell"): 0.9})
        # vocab mismatch removes window 29
        _meta(dirs["krikri-8b"], group="krikri", vocab_ok=False)
        logs = []
        r = analyze(dirs, b=20, log=lambda *x: logs.append(" ".join(map(str, x))))
        rec("vocab_mismatch_removes_window29", r["gates"]["passed"] and r.get("removed_wmt24pp_pol_window_29") and
            r["corpora"]["wmt24pp"]["n_windows"] == 31 and any("window 29" in x for x in logs), "")
        _meta(dirs["krikri-8b"], group="krikri", vocab_ok=True)
        # split / peak / eager / override gates
        m = json.loads((dirs["pllum-8b"] / "meta.json").read_text()); m["split"] = False
        (dirs["pllum-8b"] / "meta.json").write_text(json.dumps(m))
        r = analyze(dirs, b=10, log=lambda *x: None)
        rec("split_gate_caught", not r["gates"]["passed"] and any("split" in x for x in r["gates"]["reasons"]), r["gates"]["reasons"][:1])
        _meta(dirs["pllum-8b"], group="llama3")
        m = json.loads((dirs["krikri-8b"] / "meta.json").read_text()); m["ids_overrides"] = {}
        (dirs["krikri-8b"] / "meta.json").write_text(json.dumps(m))
        r = analyze(dirs, b=10, log=lambda *x: None)
        rec("ids_override_gate_caught", not r["gates"]["passed"] and any("override" in x for x in r["gates"]["reasons"]), r["gates"]["reasons"][:1])
        _meta(dirs["krikri-8b"], group="krikri", vocab_ok=True)
        rec("placebo_excludes_eng_and_taught", all("eng" not in k and "pol" not in k and "ell" not in k for k in
            analyze(dirs, b=10, log=lambda *x: None)["corpora"]["ntrex"]["placebo"]["pairs"]), "")
    print(f"selftest RESULT: {'PASS' if ok else 'FAIL'} ({sum(c['ok'] for c in checks)}/{len(checks)} checks)")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest())


if __name__ == "__main__":
    main()
