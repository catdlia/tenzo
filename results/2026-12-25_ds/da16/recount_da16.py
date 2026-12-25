#!/usr/bin/env python3
"""Independent D-A16 recount skeleton (PLAN §20/§22/§26). Own code, no import of scripts/bits_da16.py.

Real D-A16 files are intentionally NOT read here; run `selftest` on synthetic CSVs only. `verdict` is ready for
the counts when core opens the data.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys

import numpy as np

LEVELS = (8, 11, 16, 23, 32, 64)
LANGS = ("eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell")
WMT = ("eng", "ukr", "bul", "pol")
SEED, B = 0, 10000


def read_windows(path, corpus):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["corpus"] != corpus:
                continue
            lang, sch, wi = r["lang"], r["scheme"], int(r["window"])
            d = rows.setdefault(lang, {}).setdefault(sch, {})
            d[wi] = (float(r["n"]), float(r["kl_sum"]), float(r.get("lp_fp_sum", 0.0) or 0.0),
                     float(r.get("p2_sum", "nan") or "nan"))
    out = {}
    for lang, by_s in rows.items():
        out[lang] = {}
        for sch, by_w in by_s.items():
            ws = sorted(by_w)
            out[lang][sch] = dict(
                w=np.array(ws, dtype=int),
                n=np.array([by_w[w][0] for w in ws], dtype=float),
                kl=np.array([by_w[w][1] for w in ws], dtype=float),
                lp=np.array([by_w[w][2] for w in ws], dtype=float),
                p2=np.array([by_w[w][3] for w in ws], dtype=float),
            )
    return out


def draws(nw=32, b=B, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nw, (b, nw))
    C = np.zeros((b + 1, nw), dtype=float)
    C[0] = 1.0
    np.add.at(C, (np.repeat(np.arange(1, b + 1), nw), idx.ravel()), 1.0)
    return C


def crossing_delta(curves, target, clip=(-1.0, 2.0)):
    """curves: dict L -> array; returns b - 4 by last above-to-below crossing, linear in (log2 L, log KL)."""
    xs = np.log2(np.array(LEVELS, dtype=float))
    y = np.log(np.maximum(np.stack([curves[L] for L in LEVELS], -1), 1e-300))
    t = np.log(np.maximum(np.asarray(target, dtype=float), 1e-300))
    above = y > t[..., None]
    n = len(LEVELS)
    last = np.where(above.any(-1), n - 1 - np.argmax(above[..., ::-1], -1), -1)
    i = np.clip(last, 0, n - 2)
    y0 = np.take_along_axis(y, i[..., None], -1)[..., 0]
    y1 = np.take_along_axis(y, i[..., None] + 1, -1)[..., 0]
    x0, x1 = xs[i], xs[i + 1]
    den = np.where(np.abs(y1 - y0) < 1e-300, 1e-300, y1 - y0)
    bts = x0 + (t - y0) * (x1 - x0) / den
    d = bts - 4.0
    d = np.where((bts < xs[0] - 1) | (bts > xs[-1] + 1), np.nan, d)
    if clip is not None:
        d = np.clip(d, clip[0], clip[1])
    return d


def delta_boot(w, model, lang, C, prefix="u"):
    en = w[model]["eng"][f"{prefix}16"]
    target = (C @ en["kl"]) / (C @ en["n"])
    curves = {L: (C @ w[model][lang][f"{prefix}{L}"]["kl"]) / (C @ w[model][lang][f"{prefix}{L}"]["n"])
              for L in LEVELS}
    return crossing_delta(curves, target)


def quantile_ci(arr):
    arr = np.asarray(arr, float)
    good = arr[1:][np.isfinite(arr[1:])]
    return dict(point=float(arr[0]), lo=float(np.percentile(good, 2.5)) if len(good) else None,
                hi=float(np.percentile(good, 97.5)) if len(good) else None, nan=int((~np.isfinite(arr[1:])).sum()))


def nll(w, model, lang):
    return float(-w[model][lang]["fp"]["lp"].sum() / w[model][lang]["fp"]["n"].sum())


def rule_e_n(E_ukr, E_bul, E_mean, diff):
    if E_mean["hi"] is not None and E_mean["hi"] < 0.12:
        return "не повторено"
    if E_ukr["lo"] is not None and E_bul["lo"] is not None and E_ukr["lo"] > 0 and E_bul["lo"] > 0 \
            and diff["lo"] is not None and diff["lo"] > 0:
        return "повторено в контрольованому навчанні"
    return "невизначено"


def analyze(base_dir, run_dirs, corpora_langs, b=B, probe_train_meta=None, log=print):
    reasons = []
    allowed = ({"UK-1", "UK-2", "BG-1", "BG-2"}, {"UK-1", "UK-2", "BG-1"})
    if set(run_dirs) not in allowed:
        return dict(gates=dict(passed=False, reasons=[f"runs must be four names or the BG-2-cut trio, got {sorted(run_dirs)}"]))
    three = set(run_dirs) == {"UK-1", "UK-2", "BG-1"}
    loaded = {}
    metas = {}
    dirs = [("base", base_dir), *run_dirs.items()]
    for corpus, langs in corpora_langs.items():
        w = {}
        for name, d in dirs:
            try:
                m = json.loads((pathlib.Path(d) / "meta.json").read_text(encoding="utf-8"))
                w[name] = read_windows(pathlib.Path(d) / "windows.csv", corpus)
                metas[name] = m
            except Exception as e:
                reasons.append(f"{name}/{corpus}: load failed ({e})")
                continue
            if float(m.get("eager_max_abs_dlp", 1.0)) >= 1e-3:
                reasons.append(f"{name}: eager gate {m.get('eager_max_abs_dlp')} >= 1e-3")
        loaded[corpus] = w
        if "base" not in w:
            continue
        ref = w["base"]
        for lang in langs:
            if lang not in ref:
                reasons.append(f"base missing {corpus}/{lang}")
                continue
            for name in ["base", *run_dirs]:
                if name not in w or lang not in w[name]:
                    reasons.append(f"missing {corpus}/{lang} in {name}")
                    continue
                ww = w[name][lang]
                if "fp" not in ww:
                    reasons.append(f"missing fp {corpus}/{lang}/{name}")
                    continue
                if not np.array_equal(ww["fp"]["n"], ref[lang]["fp"]["n"]):
                    reasons.append(f"tokens differ {name} {corpus} {lang}")
                ks = [ww[f"u{L}"]["kl"].sum() for L in LEVELS if f"u{L}" in ww]
                if len(ks) != len(LEVELS) or not np.isfinite(ks).all() or not all(np.diff(ks) < 0):
                    reasons.append(f"KL not falling/finite {name} {corpus} {lang}")
    gpus = {}
    for name, m in metas.items():
        info = m.get("info", {})
        gpus[name] = (tuple(info.get("gpus", [])) or (info.get("device"),), m.get("gpu_name"), info.get("torch"),
                      info.get("transformers"))
    if len(set(gpus.values())) > 1:
        reasons.append(f"different measurement GPU/versions: {sorted(map(str, set(gpus.values())))}")
    # training metadata gates
    tmeta = {}
    for name, d in run_dirs.items():
        cands = [pathlib.Path(d) / "train_meta.json"]
        m = metas.get(name, {})
        if m.get("model_dir"):
            cands += [pathlib.Path(m["model_dir"]).parent / "train_meta.json", pathlib.Path(m["model_dir"]) / "train_meta.json"]
        tm = None
        for p in cands:
            if p.exists():
                tm = json.loads(p.read_text(encoding="utf-8"))
                break
        if tm is None:
            reasons.append(f"{name}: train_meta missing")
            continue
        tmeta[name] = tm
        if not tm.get("loss_finite"):
            reasons.append(f"{name}: loss_finite false/missing")
        dd = tm.get("data_dir")
        ded = pathlib.Path(dd) / "dedup_log.json" if dd else None
        if not ded or not ded.exists():
            reasons.append(f"{name}: dedup_log missing")
        else:
            dl = json.loads(ded.read_text(encoding="utf-8"))
            if not dl.get("final_overlap_zero"):
                reasons.append(f"{name}: dedup final_overlap_zero false")
        if probe_train_meta is not None and tm.get("gpu_name") != probe_train_meta.get("gpu_name"):
            reasons.append(f"{name}: training GPU {tm.get('gpu_name')} != probe {probe_train_meta.get('gpu_name')}")
    if tmeta:
        if len({tm.get("gpu_name") for tm in tmeta.values()}) > 1:
            reasons.append("training GPU names differ across runs")
        digs = [tm.get("docs_digest") for tm in tmeta.values()]
        if any(d is None for d in digs) or len(set(digs)) != len(digs):
            reasons.append("docs_digest missing or not distinct")
    # NLL gate on WMT24++: taught language at least 2% lower than base in every run
    nll_gate = {}
    if "wmt24pp" in loaded and "base" in loaded["wmt24pp"]:
        wb = loaded["wmt24pp"]["base"]
        for name in run_dirs:
            if name not in loaded["wmt24pp"]:
                continue
            taught = "ukr" if name.startswith("UK") else "bul"
            if taught not in wb or taught not in loaded["wmt24pp"][name]:
                reasons.append(f"NLL gate missing {name} {taught}")
                continue
            rb, rr = nll(wb, "base" if False else "base", taught) if False else nll({0: wb}, 0, taught), nll({0: loaded["wmt24pp"][name]}, 0, taught)
            g = dict(ok=rr <= rb * 0.98, base=rb, run=rr, ratio=rr / rb)
            nll_gate[name] = g
            if not g["ok"]:
                reasons.append(f"NLL gate failed {name} {taught}: ratio {g['ratio']:.4f} > 0.98")
    if reasons:
        log("RECOUNT D-A16 GATES FAILED:", reasons)
        return dict(gates=dict(passed=False, reasons=sorted(set(reasons))))
    out = dict(gates=dict(passed=True, reasons=[]), b=b, three_runs=three, corpora={}, nll_gate=nll_gate)
    for corpus, langs in corpora_langs.items():
        w = loaded[corpus]
        nw = len(w["base"]["eng"]["fp"]["n"])
        C = draws(nw, b)
        d = {m: {l: delta_boot(w, m, l, C) for l in langs} for m in w}
        contrasts = {}
        eu_list, eb_list = [], []
        bg_js = (1,) if three else (1, 2)
        for i in (1, 2):
            for j in bg_js:
                mA, mB = f"UK-{i}", f"BG-{j}"
                eu = d[mB]["ukr"] - d[mA]["ukr"]
                eb = d[mA]["bul"] - d[mB]["bul"]
                em = 0.5 * (eu + eb)
                contrasts[f"{mA}-{mB}"] = dict(ukr=quantile_ci(eu), bul=quantile_ci(eb), mean=quantile_ci(em))
                eu_list.append(eu); eb_list.append(eb)
        E_ukr = np.mean(np.stack(eu_list, 0), 0)
        E_bul = np.mean(np.stack(eb_list, 0), 0)
        E_mean = 0.5 * (E_ukr + E_bul)
        n_uk = d["UK-2"]["ukr"] - d["UK-1"]["ukr"] if False else None
        # replication N for the UK pair: mean of Ukrainian cheaper in UK-1 and Bulgarian cheaper in UK-2
        n_uk_eu = d["UK-2"]["ukr"] - d["UK-1"]["ukr"]
        n_uk_eb = d["UK-1"]["bul"] - d["UK-2"]["bul"]
        n_uk = 0.5 * (n_uk_eu + n_uk_eb)
        if three:
            n_bg = None; maxN = np.abs(n_uk)
        else:
            n_bg = 0.5 * ((d["BG-2"]["bul"] - d["BG-1"]["bul"]) + (d["BG-1"]["ukr"] - d["BG-2"]["ukr"]))
            maxN = np.maximum(np.abs(n_uk), np.abs(n_bg))
        maxN_pt = float(maxN[0]) if np.ndim(maxN) > 0 else float(abs(maxN))
        diff_arr = E_mean - maxN
        diff_arr[0] = E_mean[0] - maxN_pt
        E_ukr_q, E_bul_q, E_q, diff_q = map(quantile_ci, (E_ukr, E_bul, E_mean, diff_arr))
        verdict = rule_e_n(E_ukr_q, E_bul_q, E_q, diff_q)
        out["corpora"][corpus] = dict(E=E_q, E_ukr=E_ukr_q, E_bul=E_bul_q, N_uk=quantile_ci(n_uk),
                                      N_bg=(quantile_ci(n_bg) if n_bg is not None else None),
                                      max_abs_N=maxN_pt, E_minus_maxN=diff_q, verdict=verdict,
                                      contrasts=contrasts, n_windows=nw)
        log(f"RECOUNT D-A16 {corpus}: E {E_q['point']:+.3f} [{E_q['lo']:+.3f},{E_q['hi']:+.3f}] "
            f"ukr {E_ukr_q['point']:+.3f} bul {E_bul_q['point']:+.3f} max|N| {maxN_pt:.3f} "
            f"E-maxN {diff_q['point']:+.3f} [{diff_q['lo']:+.3f},{diff_q['hi']:+.3f}] -> {verdict}")
    vs = [out["corpora"][c]["verdict"] for c in out["corpora"]]
    out["overall_verdict"] = ("не повторено" if "не повторено" in vs else
                              "невизначено" if "невизначено" in vs else
                              "повторено в контрольованому навчанні" if vs and all(
                                  v == "повторено в контрольованому навчанні" for v in vs) else "невизначено")
    return out


# ---------------------------------------------------------------- selftest (synthetic CSVs only)
def _w(path, loss_shift=0.0, token_shift=0, taught=(), prefix="u"):
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("corpus,lang,scheme,window,n,kl_sum,lp_fp_sum,p2_sum\n")
        for corpus in ("ntrex", "wmt24pp"):
            for lang in LANGS:
                for wi in range(32):
                    nn = 100 + token_shift + (wi % 3)
                    lp = -1.8 * nn if lang in taught else -2.0 * nn
                    f.write(f"{corpus},{lang},fp,{wi},{nn},0,{lp:.6f},{0.3*nn:.6f}\n")
                    for L in LEVELS:
                        k = math.exp(-2.0 * (math.log2(L) - 4.0) + 0.3 * LANGS.index(lang) + loss_shift)
                        if lang in taught:
                            k *= 0.7
                        f.write(f"{corpus},{lang},{prefix}{L},{wi},{nn},{k*nn:.8f},{lp:.6f},{0.3*nn:.6f}\n")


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
        syn = td / "data"; syn.mkdir()
        (syn / "dedup_log.json").write_text(json.dumps({"final_overlap_zero": True}))
        def wm(d, name, eager=1e-5, gpu="A100", loss_finite=True, digest=None, skip_dedup=False):
            d.mkdir(parents=True, exist_ok=True)
            (d / "meta.json").write_text(json.dumps(dict(eager_max_abs_dlp=eager, gpu_name=gpu,
                info=dict(gpus=[gpu], device="cuda", torch="test", transformers="test"), model_dir=str(d / "model"))))
            if name != "base":
                (d / "model").mkdir(exist_ok=True)
                dd = syn if not skip_dedup else td / "nodata"
                (d / "train_meta.json").write_text(json.dumps(dict(loss_finite=loss_finite, gpu_name=gpu,
                    docs_digest=digest or f"digest-{name}-{d.name}", data_dir=str(dd))))
        base = td / "base"; wm(base, "base"); _w(base / "windows.csv")
        runs = {n: td / n for n in ("UK-1", "UK-2", "BG-1", "BG-2")}
        for n, d in runs.items():
            _w(d / "windows.csv", loss_shift=0.05, taught=("ukr",) if n.startswith("UK") else ("bul",)); wm(d, n)
        res = analyze(base, runs, {"ntrex": list(LANGS), "wmt24pp": list(WMT)}, b=50, log=lambda *x: None)
        rec("synthetic_four_runs_pass", res["gates"]["passed"] and res["overall_verdict"] == "повторено в контрольованому навчанні",
            res["gates"]["reasons"][:1])
        # BG-2 cut: three runs with explicit E/N rule
        runs3 = {k: v for k, v in runs.items() if k != "BG-2"}
        r3 = analyze(base, runs3, {"ntrex": list(LANGS), "wmt24pp": list(WMT)}, b=50, log=lambda *x: None)
        c3 = r3.get("corpora", {}).get("ntrex", {})
        e_form = 0.5 * (c3.get("contrasts", {}).get("UK-1-BG-1", {}).get("mean", {}).get("point", 0) +
                        c3.get("contrasts", {}).get("UK-2-BG-1", {}).get("mean", {}).get("point", 0)) if c3 else 0
        rec("synthetic_three_runs_bg2_cut", r3["gates"]["passed"] and r3["three_runs"] and c3.get("N_bg") is None and
            set(c3.get("contrasts", {})) == {"UK-1-BG-1", "UK-2-BG-1"} and abs(c3["E"]["point"] - e_form) < 1e-12 and
            abs(c3["max_abs_N"] - abs(c3["N_uk"]["point"])) < 1e-12, r3["gates"]["reasons"][:1])
        # corrupted gates: eager, tokens, KL, NLL (-2%), GPU, dedup, finite
        wm(base, "base", eager=0.01)
        r = analyze(base, runs, {"ntrex": list(LANGS)}, b=10, log=lambda *x: None)
        rec("eager_gate_caught", not r["gates"]["passed"] and "corpora" not in r and any("eager" in x for x in r["gates"]["reasons"]), "")
        wm(base, "base")
        _w(runs["UK-1"] / "windows.csv", loss_shift=0.05, taught=("ukr",), token_shift=1)
        r = analyze(base, runs, {"ntrex": list(LANGS)}, b=10, log=lambda *x: None)
        rec("token_gate_caught", not r["gates"]["passed"] and any("tokens differ" in x for x in r["gates"]["reasons"]), "")
        _w(runs["UK-1"] / "windows.csv", loss_shift=0.05, taught=("ukr",))
        # KL not falling: corrupt u64 row to be tiny smaller? make non-monotone by big factor
        p = runs["UK-2"] / "windows.csv"
        lines = p.read_text().splitlines(); outl = [lines[0]]
        for line in lines[1:]:
            parts = line.split(",")
            if parts[0] == "ntrex" and parts[1] == "bul" and parts[2] == "u64":
                parts[5] = f"{float(parts[5]) * 1000:.6f}"
            outl.append(",".join(parts))
        p.write_text("\n".join(outl) + "\n")
        r = analyze(base, runs, {"ntrex": list(LANGS)}, b=10, log=lambda *x: None)
        rec("kl_monotone_gate_caught", not r["gates"]["passed"] and any("KL not falling" in x for x in r["gates"]["reasons"]), "")
        _w(runs["UK-2"] / "windows.csv", loss_shift=0.05, taught=("bul",))
        # NLL gate: taught language equal to base (-2% not met)
        _w(runs["UK-1"] / "windows.csv", loss_shift=0.05, taught=())
        r = analyze(base, runs, {"ntrex": list(LANGS), "wmt24pp": list(WMT)}, b=10, log=lambda *x: None)
        rec("nll_gate_caught", not r["gates"]["passed"] and any("NLL gate failed" in x for x in r["gates"]["reasons"]), "")
        _w(runs["UK-1"] / "windows.csv", loss_shift=0.05, taught=("ukr",))
        wm(runs["BG-1"], "BG-1", gpu="L4")
        r = analyze(base, runs, {"ntrex": list(LANGS)}, b=10, log=lambda *x: None)
        rec("gpu_gate_caught", not r["gates"]["passed"] and any("different measurement GPU" in x for x in r["gates"]["reasons"]), "")
        wm(runs["BG-1"], "BG-1")
        wm(runs["UK-2"], "UK-2", skip_dedup=True)
        r = analyze(base, runs, {"ntrex": list(LANGS)}, b=10, log=lambda *x: None)
        rec("dedup_gate_caught", not r["gates"]["passed"] and any("dedup_log missing" in x for x in r["gates"]["reasons"]), "")
        wm(runs["UK-2"], "UK-2")
        wm(runs["BG-2"], "BG-2", loss_finite=False)
        r = analyze(base, runs, {"ntrex": list(LANGS)}, b=10, log=lambda *x: None)
        rec("loss_finite_gate_caught", not r["gates"]["passed"] and any("loss_finite" in x for x in r["gates"]["reasons"]), "")
    print(f"selftest RESULT: {'PASS' if ok else 'FAIL'} ({sum(c['ok'] for c in checks)}/{len(checks)} checks)")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    v = sub.add_parser("verdict")
    v.add_argument("--base-dir", required=True)
    v.add_argument("--runs", required=True, help="UK-1=DIR,UK-2=DIR,BG-1=DIR[,BG-2=DIR]")
    v.add_argument("--corpora", default="ntrex:eng,ukr,deu,pol,ces,bul,tur,ell;wmt24pp:eng,ukr,bul,pol")
    v.add_argument("--probe-train-meta")
    v.add_argument("--out", required=True)
    v.add_argument("--draws", type=int, default=B)
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest())
    runs = dict(x.split("=", 1) for x in a.runs.split(","))
    corp = {}
    for part in a.corpora.split(";"):
        c, ls = part.split(":", 1); corp[c] = [x.strip() for x in ls.split(",") if x.strip()]
    ptm = json.loads(pathlib.Path(a.probe_train_meta).read_text()) if a.probe_train_meta else None
    res = analyze(a.base_dir, runs, corp, b=a.draws, probe_train_meta=ptm, log=print)
    pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
