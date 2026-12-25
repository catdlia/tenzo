#!/usr/bin/env python3
"""Independent D-A21 recount skeleton (Qwen3-8B-DE / -FR). Synthetic CPU selftest only; no real data read.

Own code; does not import scripts/bits_da21.py / bits_da20.py / bits_da16.py.
"""
from __future__ import annotations
import argparse, csv, json, math, pathlib, sys
import numpy as np

LEVELS = (8, 11, 16, 23, 32, 64)
LANGS9 = ("eng", "deu", "fra", "pol", "ces", "bul", "tur", "ell", "ukr")
MODELS = ("qwen3-8b", "qwen3-8b-de", "qwen3-8b-fr")
TEACH = {"qwen3-8b-de": "deu", "qwen3-8b-fr": "fra"}
UNTAUGHT6 = ["ukr", "pol", "ces", "bul", "tur", "ell"]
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
            if key is None or r["lang"] not in LANGS9:
                continue
            raw.setdefault(r["lang"], {}).setdefault(key, {})[int(r["window"])] = (
                float(r["n"]), float(r.get("kl", r.get("kl_sum", 0.0))), float(r.get("lp_fp_sum", 0)))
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
    def one():
        idx = rng.integers(0, nw, (b, nw))
        C = np.zeros((b + 1, nw), dtype=float); C[0] = 1.0
        np.add.at(C, (np.repeat(np.arange(1, b + 1), nw), idx.ravel()), 1.0)
        return C
    one(); return dict(ntrex=one(), wmt24pp=one())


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
    arr = np.asarray(arr, float); good = arr[1:][np.isfinite(arr[1:])]
    return dict(point=float(arr[0]), lo=float(np.percentile(good, 2.5)), hi=float(np.percentile(good, 97.5)))


def deltas(w, models, langs, C, unit):
    out = {m: {} for m in models}
    for m in models:
        en = w[m]["eng"][16]
        target = (C @ en["kl"]) / (C @ en["n"]) if unit == "per_token" else C @ en["kl"]
        for lang in langs:
            curves = {L: ((C @ w[m][lang][L]["kl"]) / (C @ w[m][lang][L]["n"]) if unit == "per_token"
                          else C @ w[m][lang][L]["kl"]) for L in LEVELS}
            out[m][lang] = cross_delta(curves, target)
    return out


def rule_da21(qDE, qFR, qM):
    if qM["hi"] is not None and qM["hi"] < 0.12:
        return "не повторено"
    if qDE["lo"] is not None and qDE["lo"] > 0 and qFR["lo"] is not None and qFR["lo"] > 0:
        return "повторено"
    return "невизначено"


def nll_total(w, model, lang):
    return float(-w[model][lang]["fp"]["lp"].sum())


def analyze(dirs, b=B, log=print):
    reasons = []
    if set(dirs) != set(MODELS):
        return dict(gates=dict(passed=False, reasons=["wrong dirs"]))
    loaded, metas = {}, {}
    hwset = set()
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
            if m.get("ids_group") != "qwen_nobos":
                reasons.append(f"{name}: ids_group != qwen_nobos")
            if float(m.get("eager_max_abs_dlp", 1.0)) >= 1e-3:
                reasons.append(f"{name}: eager gate")
            info = m.get("info", {})
            if not info.get("torch") or not info.get("transformers") or not info.get("gpus"):
                reasons.append(f"{name}: incomplete hardware")
            else:
                hwset.add((tuple(info["gpus"]), info.get("torch"), info.get("transformers")))
            for lang in LANGS9:
                if lang not in w or 16 not in w[lang] or "fp" not in w[lang]:
                    reasons.append(f"missing {name} {corpus} {lang}"); continue
                if any(L not in w[lang] for L in LEVELS):
                    reasons.append(f"missing scheme {name} {corpus} {lang}"); continue
                ks = [w[lang][L]["kl"].sum() for L in LEVELS]
                if not np.isfinite(ks).all() or not all(np.diff(ks) < 0):
                    reasons.append(f"KL not falling {name} {corpus} {lang}")
    for corpus in ("ntrex", "wmt24pp"):
        ref = loaded.get(("qwen3-8b", corpus))
        if ref is None:
            continue
        for name in MODELS:
            w = loaded.get((name, corpus))
            if w is None:
                continue
            for lang in LANGS9:
                if lang in ref and lang in w and "fp" in ref[lang] and "fp" in w[lang]:
                    if not np.array_equal(ref[lang]["fp"]["n"], w[lang]["fp"]["n"]):
                        reasons.append(f"tokens differ {name} vs base {corpus} {lang}")
    if len(hwset) > 1:
        reasons.append("different hardware")
    req = all((m, "wmt24pp") in loaded and all(l in loaded[m, "wmt24pp"] for l in ("deu", "fra")) for m in MODELS)
    if not req:
        reasons.append("missing WMT data for cross NLL gate")
    else:
        wde = loaded["qwen3-8b-de", "wmt24pp"]; wfr = loaded["qwen3-8b-fr", "wmt24pp"]
        if not nll_total({0: wde}, 0, "deu") < nll_total({0: wfr}, 0, "deu"):
            reasons.append("cross NLL gate: DE deu not lower than FR deu")
        if not nll_total({0: wfr}, 0, "fra") < nll_total({0: wde}, 0, "fra"):
            reasons.append("cross NLL gate: FR fra not lower than DE fra")
    if reasons:
        log("D-A21 GATES FAILED:", reasons)
        return dict(gates=dict(passed=False, reasons=sorted(set(reasons))))
    Cs = draws(b=b)
    out = dict(gates=dict(passed=True, reasons=[]), corpora={})
    mDE, lDE, mFR, lFR = "qwen3-8b-de", "deu", "qwen3-8b-fr", "fra"
    for corpus in ("ntrex", "wmt24pp"):
        w = {m: loaded[m, corpus] for m in MODELS}; C = Cs[corpus]
        dP = deltas(w, MODELS, LANGS9, C, "per_token")
        dS = deltas(w, MODELS, LANGS9, C, "same_text")
        eDE_p = dP[mFR][lDE] - dP[mDE][lDE]
        eFR_p = dP[mDE][lFR] - dP[mFR][lFR]
        eM_p = 0.5 * (eDE_p + eFR_p)
        eDE_s = dS[mFR][lDE] - dS[mDE][lDE]
        eFR_s = dS[mDE][lFR] - dS[mFR][lFR]
        eM_s = 0.5 * (eDE_s + eFR_s)
        qDE_p, qFR_p, qM_p = ci(eDE_p), ci(eFR_p), ci(eM_p)
        qDE_s, qFR_s, qM_s = ci(eDE_s), ci(eFR_s), ci(eM_s)
        verdict = rule_da21(qDE_p, qFR_p, qM_p)
        plac = {}
        for i in range(len(UNTAUGHT6)):
            for j in range(i + 1, len(UNTAUGHT6)):
                x, y = UNTAUGHT6[i], UNTAUGHT6[j]
                arr = np.abs((dP[mFR][x] - dP[mDE][x]) - (dP[mFR][y] - dP[mDE][y])) / 2
                plac[f"{x}-{y}"] = ci(arr)
        out["corpora"][corpus] = dict(per_token=dict(langA=qDE_p, langB=qFR_p, mean=qM_p),
                                      same_text=dict(langA=qDE_s, langB=qFR_s, mean=qM_s),
                                      verdict=verdict, placebo={"pairs": plac},
                                      n_windows=len(w["qwen3-8b"]["eng"][16]["kl"]))
        log(f"D-A21 {corpus}: {verdict} per_token {qM_p['point']:+.3f} [{qM_p['lo']:+.3f},{qM_p['hi']:+.3f}]")
    vs = [out["corpora"][c]["verdict"] for c in ("ntrex", "wmt24pp")]
    out["verdict"] = "не повторено" if "не повторено" in vs else "повторено" if all(v == "повторено" for v in vs) else "невизначено"
    return out


def _w(path, scale=None, n_by=None, nll_by=None):
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    scale = scale or {}; n_by = n_by or {}; nll_by = nll_by or {}
    with open(path, "w", encoding="utf-8") as f:
        f.write("corpus,lang,scheme,window,n,kl_sum,lp_fp_sum,p2_sum\n")
        for corpus in ("ntrex", "wmt24pp"):
            for lang in LANGS9:
                nn = n_by.get((corpus, lang), 200)
                for wi in range(32):
                    lp = -2.0 * nn * nll_by.get((corpus, lang), 1.0)
                    f.write(f"{corpus},{lang},fp,{wi},{nn},0,{lp:.6f},{0.3*nn:.6f}\n")
                    for L in LEVELS:
                        dv = scale.get((corpus, lang), 0.2)
                        k = math.exp(-2.0 * (math.log2(L) - 4.0)) * 2.0 ** (2.0 * dv)
                        f.write(f"{corpus},{lang},u{L},{wi},{nn},{k*nn:.8f},{lp:.6f},{0.3*nn:.6f}\n")


def _meta(d, eager=1e-5):
    d = pathlib.Path(d); d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps(dict(regime="legacy32", ids_group="qwen_nobos",
        eager_max_abs_dlp=eager, info=dict(gpus=["NVIDIA L4"], device="cuda", torch="t", transformers="f"))))


def selftest():
    import tempfile
    ok = True; checks = []
    def rec(name, cond, info=""):
        nonlocal ok
        checks.append(dict(name=name, ok=bool(cond), info=str(info)))
        print(f"selftest {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)
        ok = ok and bool(cond)
    def q(lo, hi): return dict(point=(lo + hi) / 2, lo=float(lo), hi=float(hi))
    rec("rule_not_repeated_first", rule_da21(q(0.1, 0.3), q(0.1, 0.3), q(-0.05, 0.11)) == "не повторено")
    rec("rule_repeated", rule_da21(q(0.1, 0.3), q(0.1, 0.3), q(0.1, 0.4)) == "повторено")
    rec("rule_undetermined", rule_da21(q(-0.01, 0.2), q(0.1, 0.3), q(0.1, 0.4)) == "невизначено")
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td); dirs = {m: td / m for m in MODELS}
        for m in MODELS: _meta(dirs[m])
        def base_scale(name):
            sc = {}
            for c in ("ntrex", "wmt24pp"):
                for l in LANGS9:
                    if name == "qwen3-8b-de" and l == "deu": dv = 0.5
                    elif name == "qwen3-8b-fr" and l == "deu": dv = 0.9
                    elif name == "qwen3-8b-de" and l == "fra": dv = 0.9
                    elif name == "qwen3-8b-fr" and l == "fra": dv = 0.5
                    else: dv = 0.2
                    sc[(c, l)] = dv
            return sc
        def write_clean():
            for m in MODELS:
                nll = {}
                if m == "qwen3-8b-de": nll[("wmt24pp", "deu")] = 0.9
                if m == "qwen3-8b-fr": nll[("wmt24pp", "fra")] = 0.9
                _w(dirs[m] / "windows.csv", scale=base_scale(m), nll_by=nll)
        write_clean()
        r = analyze(dirs, b=20, log=lambda *x: None)
        rec("synthetic_pass", r["gates"]["passed"], r["gates"]["reasons"][:1])
        rec("synthetic_repeated", r.get("verdict") == "повторено", r.get("verdict"))
        rec("placebo_six_without_eng", len(r["corpora"]["ntrex"]["placebo"]["pairs"]) == 15 and
            all("eng" not in k.split("-") for k in r["corpora"]["ntrex"]["placebo"]["pairs"]), "")
        # cross NLL failure: FR gets much lower lp on deu (NLL FR deu < NLL DE deu)
        p = dirs["qwen3-8b-fr"] / "windows.csv"
        lines = p.read_text().splitlines(); outl = [lines[0]]
        for line in lines[1:]:
            parts = line.split(",")
            if parts[0] == "wmt24pp" and parts[1] == "deu":
                parts[6] = f"{float(parts[6]) * 0.8:.6f}"
            outl.append(",".join(parts))
        p.write_text("\n".join(outl) + "\n")
        r = analyze(dirs, b=10, log=lambda *x: None)
        rec("cross_nll_failure_caught", not r["gates"]["passed"] and any("cross NLL" in x for x in r["gates"]["reasons"]) and "corpora" not in r,
            r["gates"]["reasons"][:1])
        write_clean()
        # different tokens caught
        _w(dirs["qwen3-8b-fr"] / "windows.csv", scale=base_scale("qwen3-8b-fr"), n_by={("ntrex", "pol"): 201},
           nll_by={("wmt24pp", "fra"): 0.9})
        r = analyze(dirs, b=10, log=lambda *x: None)
        rec("token_mismatch_caught", not r["gates"]["passed"] and any("tokens differ" in x for x in r["gates"]["reasons"]), r["gates"]["reasons"][:1])
        write_clean()
        # missing language caught
        p = dirs["qwen3-8b-de"] / "windows.csv"
        keep = [ln for ln in p.read_text().splitlines() if not ln.startswith("ntrex,ell,")]
        p.write_text("\n".join(keep) + "\n")
        r = analyze(dirs, b=10, log=lambda *x: None)
        rec("missing_language_caught", not r["gates"]["passed"] and any("missing qwen3-8b-de ntrex ell" in x for x in r["gates"]["reasons"]), r["gates"]["reasons"][:1])
        # eager gate caught
        write_clean(); _meta(dirs["qwen3-8b-de"], eager=0.01)
        r = analyze(dirs, b=10, log=lambda *x: None)
        rec("eager_gate_caught", not r["gates"]["passed"] and any("eager" in x for x in r["gates"]["reasons"]), r["gates"]["reasons"][:1])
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
