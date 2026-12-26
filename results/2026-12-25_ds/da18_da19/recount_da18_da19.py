#!/usr/bin/env python3
"""Independent D-A18 / D-A19 recount skeleton (PLAN §22/§23/@bfef2a27). Synthetic CPU tests only.

No imports of scripts/bits_da18_da19.py or scripts/bits_da16.py; no real D-A18/D-A19 data are read here.
"""
from __future__ import annotations
import argparse, csv, json, math, pathlib, sys
import numpy as np

LEVELS = (8, 11, 16, 23, 32, 64)
LANGS8 = ("eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell")
WMT = ("eng", "ukr", "bul", "pol")
A18_MODELS = ("pretrained", "instruct", "mamaylm-9b", "bggpt-9b")
PAIRS_ROT = {"7b": {"bielik-7b": "pol", "leolm-7b": "deu"},
             "9b": {"mamaylm-9b": "ukr", "bggpt-9b": "bul"}}
B, SEED = 10000, 0


def load_windows(d, corpus):
    p = pathlib.Path(d) / "windows.csv"
    raw = {}
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("corpus") != corpus or r.get("variant", "a") != "a":
                continue
            sch = r["scheme"]
            key = "fp" if sch == "fp" else (int(sch[1:]) if sch.startswith("u") and sch[1:].isdigit() and int(sch[1:]) in LEVELS else None)
            if key is None:
                continue
            d = raw.setdefault(r["lang"], {}).setdefault(key, {})
            d[int(r["window"])] = (float(r["n"]), float(r.get("kl", r.get("kl_sum", 0.0))), float(r.get("lp_fp_sum", 0)))
    out = {}
    for lang, byL in raw.items():
        out[lang] = {}
        for key, byw in byL.items():
            ws = sorted(byw)
            out[lang][key] = dict(n=np.array([byw[w][0] for w in ws]), kl=np.array([byw[w][1] for w in ws]),
                                  lp=np.array([byw[w][2] for w in ws]), w=np.array(ws))
    return out


def draws(nw=32, b=B, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nw, (b, nw))
    C = np.zeros((b + 1, nw), dtype=float); C[0] = 1.0
    np.add.at(C, (np.repeat(np.arange(1, b + 1), nw), idx.ravel()), 1.0)
    return C


def ci(arr):
    arr = np.asarray(arr, float); good = arr[1:][np.isfinite(arr[1:])]
    return dict(point=float(arr[0]), lo=float(np.percentile(good, 2.5)), hi=float(np.percentile(good, 97.5)))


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


def delta_boot(w, model, lang, C, prefix="u"):
    en = w[model]["eng"][16]
    target = (C @ en["kl"]) / (C @ en["n"])
    curves = {L: (C @ w[model][lang][L]["kl"]) / (C @ w[model][lang][L]["n"]) for L in LEVELS}
    return cross_delta(curves, target)


def no_anchor(base, model, lang, C):
    b = base[16]; m = model[16]
    kb = (C @ b["kl"]) / (C @ b["n"])
    km = (C @ m["kl"]) / (C @ m["n"])
    return 0.5 * np.log2(kb / km)


def nll_total(w, lang):
    return float(-w[lang]["fp"]["lp"].sum())


def _meta(d):
    return json.loads((pathlib.Path(d) / "meta.json").read_text(encoding="utf-8"))


def _eager(m):
    if "eager_max_abs_dlp" in m:
        return float(m["eager_max_abs_dlp"])
    runs = m.get("runs")
    if isinstance(runs, dict) and runs:
        vals = [r.get("eager_max_abs_dlp") for r in runs.values() if isinstance(r, dict)]
        if vals and all(v is not None for v in vals):
            return max(float(v) for v in vals)
    return None


def _rot(m):
    args = m.get("args") if isinstance(m.get("args"), dict) else {}
    rp = m.get("rot_pre", args.get("rot_pre")); rs = m.get("rot_seed", args.get("rot_seed"))
    return None if rp is None or rs is None else (int(rp), int(rs))


def _hw(m):
    info = m.get("info", {})
    gpus = tuple(info.get("gpus", [])) or ((info.get("device"),) if info.get("device") else ())
    return gpus, m.get("gpu_name"), info.get("torch"), info.get("transformers")


def analyze_a18(dirs, b=B, log=print):
    reasons = []
    if set(dirs) != set(A18_MODELS):
        return dict(gates=dict(passed=False, reasons=[f"dirs must be {list(A18_MODELS)}"]))
    loaded, metas = {}, {}
    for corpus in ("ntrex", "wmt24pp"):
        for name in A18_MODELS:
            try:
                m = _meta(dirs[name]); w = load_windows(dirs[name], corpus)
            except Exception as e:
                reasons.append(f"{name}/{corpus}: {e}"); continue
            metas.setdefault(name, m); loaded[name, corpus] = w
            eg = _eager(m)
            if eg is None or eg >= 1e-3:
                reasons.append(f"{name}: eager gate {eg}")
            if _rot(m) != (0, 0):
                reasons.append(f"{name}: rotation meta is not (0,0)")
            if m.get("ids_group") not in (None, "gemma2"):
                reasons.append(f"{name}: ids_group {m.get('ids_group')} != gemma2")
            hw = _hw(m)
            if not hw[0] or hw[2] is None or hw[3] is None:
                reasons.append(f"{name}: incomplete hardware meta")
            elif not any("A100" in str(g) for g in hw[0]):
                reasons.append(f"{name}: D-A18 must be measured on A100 ({hw[0]})")
            for lang in LANGS8:
                if lang not in w or "fp" not in w[lang] or 16 not in w[lang]:
                    reasons.append(f"missing {name} {corpus} {lang}"); continue
                ks = [w[lang][L]["kl"].sum() for L in LEVELS if L in w[lang]]
                if len(ks) != len(LEVELS) or not np.isfinite(ks).all() or not all(np.diff(ks) < 0):
                    reasons.append(f"KL not falling {name} {corpus} {lang}")
    hws = {name: _hw(m) for name, m in metas.items()}
    if len(set(hws.values())) > 1:
        reasons.append("different hardware across models")
    for corpus in ("ntrex", "wmt24pp"):
        ref = loaded.get(("pretrained", corpus))
        if ref is not None:
            for name in A18_MODELS:
                w = loaded.get((name, corpus))
                if w is None:
                    continue
                for lang in LANGS8:
                    if lang in ref and lang in w and "fp" in ref[lang] and "fp" in w[lang] and \
                            not np.array_equal(ref[lang]["fp"]["n"], w[lang]["fp"]["n"]):
                        reasons.append(f"tokens differ {name} vs pretrained {corpus} {lang}")
    req = all((m, "wmt24pp") in loaded and all(l in loaded[m, "wmt24pp"] for l in ("eng", "ukr", "bul"))
              for m in A18_MODELS)
    if not req:
        reasons.append("missing WMT24++ data for NLL gate")
    else:
        wp, wi = loaded["pretrained", "wmt24pp"], loaded["instruct", "wmt24pp"]
        wm, wb = loaded["mamaylm-9b", "wmt24pp"], loaded["bggpt-9b", "wmt24pp"]
        if not nll_total(wp, "eng") < nll_total(wi, "eng"):
            reasons.append("NLL gate: pretrained eng not lower than instruct eng")
        for model, sib, taught in ((wm, wb, "ukr"), (wb, wm, "bul")):
            if not nll_total(model, taught) < nll_total(wi, taught):
                reasons.append(f"NLL gate: {taught} model not lower than instruct")
            if not nll_total(model, taught) < nll_total(sib, taught):
                reasons.append(f"NLL gate: {taught} model not lower than sibling")
    if reasons:
        log("D-A18 GATES FAILED:", reasons)
        return dict(gates=dict(passed=False, reasons=sorted(set(reasons))))
    C = draws(b=b)
    out = dict(gates=dict(passed=True, reasons=[]), corpora={})
    for corpus in ("ntrex", "wmt24pp"):
        w = {m: loaded[m, corpus] for m in A18_MODELS}
        tres = {}
        for base in ("pretrained", "instruct"):
            for model, taught in (("mamaylm-9b", "ukr"), ("bggpt-9b", "bul")):
                eff = no_anchor(w[base][taught], w[model][taught], taught, C)
                q = ci(eff)
                verdict = "подешевшала" if q["lo"] > 0 else "подорожчала" if q["hi"] < 0 else "не встановлено"
                tres[f"{base}|{model}|{taught}"] = dict(no_anchor=q, verdict=verdict)
        dP = {m: {l: delta_boot(w, m, l, C) for l in LANGS8} for m in A18_MODELS}
        mA, lA, mB, lB = "mamaylm-9b", "ukr", "bggpt-9b", "bul"
        eA = dP[mB][lA] - dP[mA][lA]; eB = dP[mA][lB] - dP[mB][lB]; eM = 0.5 * (eA + eB)
        sib = dict(ukr=ci(eA), bul=ci(eB), mean=ci(eM))
        sv = "не повторено" if sib["mean"]["hi"] < 0.12 else ("повторено" if sib["ukr"]["lo"] > 0 and sib["bul"]["lo"] > 0 else "невизначено")
        out["corpora"][corpus] = dict(results=tres, sibling=sib, sibling_verdict=sv)
        log(f"D-A18 {corpus} sibling {sv} mean {sib['mean']['point']:+.3f}")
    return out


def _drop_missing_check(manifest, pair):
    reasons = []
    spec = PAIRS_ROT[pair]
    if pair == "7b":
        required = {"1", "2"}
    else:
        required = {"0", "1", "2"}
    if set(manifest.get("models", {})) != set(spec):
        reasons.append(f"manifest models must be {sorted(spec)}")
    for model, info in manifest.get("models", {}).items():
        dirs = info.get("dirs") or {}
        miss = sorted(required - set(dirs))
        if miss:
            reasons.append(f"{model}: missing rotation(s) {miss}")
        if info.get("lang") != spec.get(model):
            reasons.append(f"{model}: manifest lang {info.get('lang')} != {spec.get(model)}")
    return reasons


def rot_verdict(qA, qB, qM):
    if qM["hi"] is not None and qM["hi"] < 0.12:
        return "не повторено"
    if qA["lo"] is not None and qA["lo"] > 0 and qB["lo"] is not None and qB["lo"] > 0:
        return "повторено"
    return "невизначено"


def rotation_comparison(effs):
    """max |effect(k) - effect(0)| from POINT estimates only; CI of difference comes from bootstrap tails."""
    out = {}
    for k in ("1", "2"):
        if k not in effs:
            continue
        pt = effs[k]["mean"]["point"]; p0 = effs["0"]["mean"]["point"] if "0" in effs else None
        out[k] = dict(point_diff=(abs(pt - p0) if p0 is not None else None))
    if all(k in effs for k in ("0", "1", "2")):
        out["mean_three_point"] = (effs["0"]["mean"]["point"] + effs["1"]["mean"]["point"] + effs["2"]["mean"]["point"]) / 3.0
    return out


def analyze_a19(manifest, pair, b=B, log=print):
    reasons = _drop_missing_check(manifest, pair)
    spec = PAIRS_ROT.get(pair)
    if spec is None:
        return dict(gates=dict(passed=False, reasons=[f"unknown pair {pair}"]))
    if reasons:
        log("D-A19 GATES FAILED:", reasons)
        return dict(gates=dict(passed=False, reasons=sorted(set(reasons))))
    required = {"1", "2"} if pair == "7b" else {"0", "1", "2"}
    loaded, metas = {}, {}
    hw12 = set(); gn = set()
    for model, info in manifest["models"].items():
        for k in sorted(required):
            d = info["dirs"][k]
            try:
                m = _meta(d); w = {c: load_windows(d, c) for c in ("ntrex", "wmt24pp")}
            except Exception as e:
                reasons.append(f"{model}/{k}: {e}"); continue
            metas[model, k] = m; loaded[model, k] = w
            eg = _eager(m)
            if eg is None or eg >= 1e-3:
                reasons.append(f"{model}/{k}: eager gate {eg}")
            if _rot(m) != (int(k), 0):
                reasons.append(f"{model}/{k}: rotation meta {_rot(m)} != ({k},0)")
            exp_group = "mistral" if pair == "7b" else "gemma2"
            if m.get("ids_group") != exp_group:
                reasons.append(f"{model}/{k}: ids_group {m.get('ids_group')} != {exp_group}")
            hw = _hw(m)
            if not hw[0] or hw[2] is None or hw[3] is None:
                reasons.append(f"{model}/{k}: incomplete hardware meta")
            else:
                if pair == "7b":
                    if not (len(hw[0]) == 1 and str(hw[0][0]).strip() == "NVIDIA L4"):
                        reasons.append(f"{model}/{k}: D-A19 7B must be exact NVIDIA L4, got {hw[0]}")
                    if k in ("1", "2"):
                        hw12.add(hw)
                else:
                    hw12.add(hw)
                gn.add(hw[0])
            for corpus in ("ntrex", "wmt24pp"):
                ww = w[corpus]
                for lang in ("eng", info["lang"], spec[[x for x in spec if x != model][0]]):
                    if lang not in ww or "fp" not in ww[lang] or any(L not in ww[lang] for L in LEVELS):
                        reasons.append(f"missing language/scheme {model}/{k}/{corpus}/{lang}"); continue
                    ks = [ww[lang][L]["kl"].sum() for L in LEVELS]
                    if not np.isfinite(ks).all() or not np.diff(ks).tolist() or not all(np.diff(ks) < 0):
                        reasons.append(f"KL not falling {model}/{k}/{corpus}/{lang}")
    if len(hw12) > 1:
        reasons.append(f"different GPU/versions in pair/rotations: {sorted(map(str, hw12))}")
    if len(gn) > 1:
        reasons.append(f"different GPU names: {sorted(map(str, gn))}")
    # tokens equal across models/rotations
    for corpus in ("ntrex", "wmt24pp"):
        models = list(spec)
        ref = loaded.get((models[0], sorted(required)[0]), {}).get(corpus)
        if ref:
            for lang in ("eng", spec[models[0]], spec[models[1]]):
                if lang not in ref or "fp" not in ref[lang]:
                    continue
                for model in models:
                    for k in required:
                        w = loaded.get((model, k), {}).get(corpus)
                        if w and lang in w and "fp" in w[lang] and not np.array_equal(ref[lang]["fp"]["n"], w[lang]["fp"]["n"]):
                            reasons.append(f"tokens differ {model}/{k}/{corpus}/{lang} vs {models[0]}")
    if reasons:
        log("D-A19 GATES FAILED:", reasons)
        return dict(gates=dict(passed=False, reasons=sorted(set(reasons))))
    out = dict(gates=dict(passed=True, reasons=[]), pair=pair, corpora={})
    mA, mB = list(spec); lA, lB = spec[mA], spec[mB]
    for corpus in ("ntrex", "wmt24pp"):
        C = draws(b=b)
        effs = {}
        for k in sorted(required, key=lambda x: int(x)):
            w = {mA: loaded[mA, k][corpus], mB: loaded[mB, k][corpus]}
            dA = delta_boot(w, mA, lA, C); dB = delta_boot(w, mB, lB, C)
            dA_mB = delta_boot(w, mB, lA, C); dB_mA = delta_boot(w, mA, lB, C)
            eA = dA_mB - dA; eB = dB_mA - dB; eM = 0.5 * (eA + eB)
            qA, qB, qM = ci(eA), ci(eB), ci(eM)
            effs[k] = dict(langA=qA, langB=qB, mean=qM, verdict=rot_verdict(qA, qB, qM),
                           boot_mean=eM)
        # a missing rot0 for 7b: point differences not defined; stability uses rot1/2 only
        bad = [k for k in ("1", "2") if effs[k]["verdict"] == "не повторено"]
        und = [k for k in ("1", "2") if effs[k]["verdict"] == "невизначено"]
        if bad:
            stability = "не повторено: " + ", ".join(f"обертання {k}" for k in bad)
        elif not und and all(effs[k]["verdict"] == "повторено" for k in ("1", "2")):
            stability = "стійко до обертання"
        else:
            stability = "невизначено для обертання " + ",".join(und)
        comp = rotation_comparison(effs)
        out["corpora"][corpus] = dict(rotations={k: {kk: vv for kk, vv in v.items() if kk != "boot_mean"}
                                                    for k, v in effs.items()},
                                      comparisons=comp, stability=stability)
        log(f"D-A19 {pair} {corpus}: {stability}")
    stab = [out["corpora"][c]["stability"] for c in ("ntrex", "wmt24pp")]
    out["stability"] = ("не повторено" if any("не повторено" in x for x in stab) else
                        "стійко до обертання" if all(x == "стійко до обертання" for x in stab) else "невизначено")
    return out


def _w(path, scale=None, n_by=None, nll_by=None):
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    scale = scale or {}; n_by = n_by or {}; nll_by = nll_by or {}
    with open(path, "w", encoding="utf-8") as f:
        f.write("corpus,lang,scheme,window,n,kl_sum,lp_fp_sum,p2_sum\n")
        for corpus in ("ntrex", "wmt24pp"):
            for lang in LANGS8:
                nn = n_by.get((corpus, lang), 200)
                for wi in range(32):
                    lp = -2.0 * nn * nll_by.get((corpus, lang), 1.0)
                    f.write(f"{corpus},{lang},fp,{wi},{nn},0,{lp:.6f},{0.3*nn:.6f}\n")
                    for L in LEVELS:
                        dv = scale.get((corpus, lang), 0.2)
                        k = math.exp(-2.0 * (math.log2(L) - 4.0)) * 2.0 ** (2.0 * dv)
                        f.write(f"{corpus},{lang},u{L},{wi},{nn},{k*nn:.8f},{lp:.6f},{0.3*nn:.6f}\n")


def _meta_write(d, gpu=("NVIDIA A100-SXM4-40GB",), rot_pre=0, eager=1e-5, ids_group="gemma2"):
    d = pathlib.Path(d); d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps(dict(
        rot_pre=rot_pre, rot_seed=0, eager_max_abs_dlp=eager, ids_group=ids_group,
        gpu_name=gpu[0], info=dict(gpus=list(gpu), device="cuda", torch="2.8", transformers="5.14.1"))))


def selftest():
    import tempfile
    ok = True; checks = []
    def rec(name, cond, info=""):
        nonlocal ok
        checks.append(dict(name=name, ok=bool(cond), info=str(info)))
        print(f"selftest {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)
        ok = ok and bool(cond)
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        # ---------- D-A18 synthetic ----------
        dirs = {m: td / "a18" / m for m in A18_MODELS}
        def write_a18(n_by=None, nll_factors=None):
            n_by = n_by or {}; nll_factors = nll_factors or {}
            for m in A18_MODELS:
                sc = {}
                for c in ("ntrex", "wmt24pp"):
                    for l in LANGS8:
                        if m == "mamaylm-9b" and l == "ukr": dv = 0.3
                        elif m == "bggpt-9b" and l == "bul": dv = 0.3
                        else: dv = 0.6
                        sc[(c, l)] = dv
                nf = {}
                for (mm, c, l), v in nll_factors.items():
                    if mm == m: nf[(c, l)] = v
                _w(dirs[m] / "windows.csv", scale=sc, n_by=n_by, nll_by=nf)
                _meta_write(dirs[m], gpu=("NVIDIA A100-SXM4-40GB",), ids_group="gemma2")
        # nll: instruct normal; pretrained eng lower; taught lower in own model and vs sibling
        nf = {("pretrained", "wmt24pp", "eng"): 0.9,
              ("mamaylm-9b", "wmt24pp", "ukr"): 0.9, ("bggpt-9b", "wmt24pp", "bul"): 0.9}
        write_a18(nll_factors=nf)
        r = analyze_a18(dirs, b=20, log=lambda *x: None)
        rec("a18_synthetic_pass", r["gates"]["passed"], r["gates"]["reasons"][:1])
        # corrupted eager
        _meta_write(dirs["mamaylm-9b"], gpu=("NVIDIA A100-SXM4-40GB",), eager=0.01, ids_group="gemma2")
        r = analyze_a18(dirs, b=10, log=lambda *x: None)
        rec("a18_eager_caught", not r["gates"]["passed"] and any("eager" in x for x in r["gates"]["reasons"]), r["gates"]["reasons"][:1])
        _meta_write(dirs["mamaylm-9b"], gpu=("NVIDIA A100-SXM4-40GB",), ids_group="gemma2")
        # different GPU in pair
        _meta_write(dirs["bggpt-9b"], gpu=("NVIDIA L4",), ids_group="gemma2")
        r = analyze_a18(dirs, b=10, log=lambda *x: None)
        rec("a18_different_gpu_caught", not r["gates"]["passed"] and any("different hardware" in x or "A100" in x for x in r["gates"]["reasons"]),
            r["gates"]["reasons"][:1])
        _meta_write(dirs["bggpt-9b"], gpu=("NVIDIA A100-SXM4-40GB",), ids_group="gemma2")
        # token mismatch
        _w(dirs["instruct"] / "windows.csv", n_by={("ntrex", "eng"): 201}, nll_by={})
        r = analyze_a18(dirs, b=10, log=lambda *x: None)
        rec("a18_token_mismatch_caught", not r["gates"]["passed"] and any("tokens differ" in x for x in r["gates"]["reasons"]), r["gates"]["reasons"][:1])
        write_a18(nll_factors=nf)
        # ---------- D-A19 synthetic (7b rotations 1,2 only on L4) ----------
        def make_19(pair, rots, gpu=("NVIDIA L4",), unequal_gpu=False, missing_rot=False):
            spec = PAIRS_ROT[pair]
            manifest = {"pair": pair, "models": {}}
            for mdl, taught in spec.items():
                dirs_m = {}
                for k in rots:
                    d = td / pair / mdl / f"rot{k}"; dirs_m[str(k)] = str(d)
                    sc = {}
                    for c in ("ntrex", "wmt24pp"):
                        for l in LANGS8:
                            if mdl == "bielik-7b" and l == "pol": dv = 0.4
                            elif mdl == "leolm-7b" and l == "deu": dv = 0.4
                            else: dv = 0.7
                            sc[(c, l)] = dv
                    _w(d / "windows.csv", scale=sc)
                    g = ("NVIDIA L40S",) if (unequal_gpu and mdl == "leolm-7b" and k == 2) else gpu
                    _meta_write(d, gpu=g, rot_pre=int(k), ids_group=("mistral" if pair == "7b" else "gemma2"))
                manifest["models"][mdl] = {"lang": taught, "dirs": dirs_m}
            return manifest
        m7 = make_19("7b", [1, 2])
        r = analyze_a19(m7, "7b", b=20, log=lambda *x: None)
        rec("a19_7b_rot12_pass", r["gates"]["passed"] and r["stability"] == "стійко до обертання", r.get("gates", {}).get("reasons", [])[:1])
        rec("a19_missing_rotation_1_caught", not analyze_a19(make_19("7b", [2]), "7b", b=10, log=lambda *x: None)["gates"]["passed"], "")
        rec("a19_missing_rotation_2_caught", not analyze_a19(make_19("7b", [1]), "7b", b=10, log=lambda *x: None)["gates"]["passed"], "")
        r = analyze_a19(make_19("7b", [1, 2], unequal_gpu=True), "7b", b=10, log=lambda *x: None)
        rec("a19_different_gpu_in_pair_caught", not r["gates"]["passed"] and any("different GPU" in x for x in r["gates"]["reasons"]), r["gates"]["reasons"][:1])
        r = analyze_a19(make_19("7b", [1, 2], gpu=("NVIDIA L4",)), "7b", b=10, log=lambda *x: None)
        rec("a19_l4_accepted", r["gates"]["passed"])
        # bootstrap tail error: point diff must ignore huge bootstrap tail outliers
        effs = {"0": {"mean": dict(point=0.50, lo=0.45, hi=0.55)},
                "1": {"mean": dict(point=0.52, lo=0.47, hi=0.57)},
                "2": {"mean": dict(point=0.49, lo=0.44, hi=0.54)}}
        comp = rotation_comparison(effs)
        tail_saved = {"0": {"mean": dict(point=0.50, lo=0.45, hi=0.55)},
                      "1": {"mean": dict(point=0.52, lo=0.47, hi=0.57)},
                      "2": {"mean": dict(point=0.49, lo=0.44, hi=0.54)}}
        # add wild bootstrap tails: point estimates unchanged, so point diffs must stay |.52-.50|=0.02
        tail_saved["1"]["mean"]["lo"] = -999.0; tail_saved["1"]["mean"]["hi"] = 999.0
        comp2 = rotation_comparison(tail_saved)
        rec("bootstrap_tail_not_used_for_point_diff", abs(comp2["1"]["point_diff"] - 0.02) < 1e-12 and
            abs(comp["2"]["point_diff"] - 0.01) < 1e-12, comp2)
        rec("a19_mean_three_point_ignores_tails", abs(comp2["mean_three_point"] - (0.5 + 0.52 + 0.49) / 3) < 1e-12)
        # corrupted eager in rotation 2
        p = td / "7b" / "bielik-7b" / "rot2" / "meta.json"
        m = json.loads(p.read_text()); m["eager_max_abs_dlp"] = 0.01; p.write_text(json.dumps(m))
        r = analyze_a19(m7, "7b", b=10, log=lambda *x: None)
        rec("a19_eager_gate_caught", not r["gates"]["passed"] and any("eager" in x for x in r["gates"]["reasons"]), r["gates"]["reasons"][:1])
        _meta_write(td / "7b" / "bielik-7b" / "rot2", gpu=("NVIDIA L4",), rot_pre=2, ids_group="mistral")
        # corrupted token count in one rotation
        pth = td / "7b" / "leolm-7b" / "rot1" / "windows.csv"
        lines = pth.read_text().splitlines(); outl = [lines[0]]
        for ln in lines[1:]:
            parts = ln.split(",")
            if parts[0] == "ntrex" and parts[1] == "pol" and parts[3] == "0":
                parts[4] = str(int(parts[4]) + 1)
            outl.append(",".join(parts))
        pth.write_text("\n".join(outl) + "\n")
        r = analyze_a19(m7, "7b", b=10, log=lambda *x: None)
        rec("a19_token_mismatch_caught", not r["gates"]["passed"] and any("tokens differ" in x for x in r["gates"]["reasons"]), r["gates"]["reasons"][:1])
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
