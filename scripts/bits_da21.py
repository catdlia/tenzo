#!/usr/bin/env python3
"""D-A21: sixth sibling pair Qwen3-8B-DE / Qwen3-8B-FR on Qwen3-8B-Base (CoT-SFT ~10B), PLAN section 24.

Commands: measure, memory-probe, verdict, check-ids, selftest.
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
LANGS9 = ("eng", "deu", "fra", "pol", "ces", "bul", "tur", "ell", "ukr")
MODELS = {
    "qwen3-8b": ("Qwen/Qwen3-8B-Base", "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"),
    "qwen3-8b-de": ("lightonai/Qwen3-8B-DE", "fe14e4e54a5ad6dafbbbaed05b8ec4418097af6f"),
    "qwen3-8b-fr": ("lightonai/Qwen3-8B-FR", "a53d601e18842b62bd43b3718cf3900ba2d7bbf6"),
}
DIR_KEYS = ("qwen3-8b", "qwen3-8b-de", "qwen3-8b-fr")
IDS_GROUP = "qwen_nobos"
NTREX_IDS_DIR = ROOT / "results/2026-12-22_bits/ids"
WMT_IDS_DIR = ROOT / "results/2026-12-22_support/wmt24pp/ids"
LABEL = "CoT-SFT, ~10B tokens"


def ids_files():
    return [NTREX_IDS_DIR / f"ntrex_{IDS_GROUP}_{l}.ids" for l in LANGS9] + \
           [WMT_IDS_DIR / f"wmt24pp_{IDS_GROUP}_{l}.ids" for l in LANGS9]


def check_ids():
    reasons = []
    for p, meta_p in [(NTREX_IDS_DIR, NTREX_IDS_DIR.parent.parent.parent / "results/2026-12-22_bits/ids_meta.json"),
                      (WMT_IDS_DIR, WMT_IDS_DIR.parent / "ids_meta.json")]:
        if not meta_p.exists():
            reasons.append(f"missing meta {meta_p}")
            continue
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        gm = meta.get("groups", {}).get(IDS_GROUP)
        if not gm:
            reasons.append(f"{meta_p}: no group {IDS_GROUP}")
            continue
        for l in LANGS9:
            fn = f"{'ntrex' if p == NTREX_IDS_DIR else 'wmt24pp'}_{IDS_GROUP}_{l}.ids"
            fp = p / fn
            if not fp.exists():
                reasons.append(f"missing {fp}")
            elif fn not in gm.get("files", {}):
                reasons.append(f"ids_meta missing {fn}")
            elif D16.sha256_text(fp.read_text(encoding="utf-8")) != gm["files"][fn]["sha256"]:
                reasons.append(f"sha mismatch {fn}")
    return reasons


def longest_qwen_wmt():
    """Longest window of wmt24pp ell (amendment 4: memory probe on wmt24pp ell)."""
    p = WMT_IDS_DIR / f"wmt24pp_{IDS_GROUP}_ell.ids"
    best = None
    for wi, line in enumerate(p.read_text(encoding="utf-8").splitlines()):
        n = len(line.split())
        if best is None or n > best[2]:
            best = ("ell", wi, n)
    return best


def measure_cmd(a):
    corpora = D16.parse_corpora(a.corpora)
    schemes = [x for x in (a.schemes or "u8,u11,u16,u23,u32,u64").split(",") if x]
    target = longest_qwen_wmt()
    peak_target = ("wmt24pp", target[0], target[1]) if target is not None else None
    D16.measure_model(a.model_dir, a.out, a.run_name, corpora, schemes, stage="cache", device=a.device,
                      regime="legacy32", threads=a.threads, eager_windows=a.eager_windows,
                      rot_pre=a.rot_pre, rot_seed=a.rot_seed, ids_group=a.ids_group or IDS_GROUP,
                      rows=a.rows, split=a.split, peak_target=peak_target, log=print)


def memory_probe_cmd(a):
    import torch
    import bits_measure as BM
    target = longest_qwen_wmt()
    assert target is not None, "no qwen_nobos WMT ids"
    lang, wi, ntok = target
    seqs, off = BM.read_ids("wmt24pp", IDS_GROUP, lang, 0)
    seq = seqs[wi]
    schemes = [f"u{L}" for L in LEVELS]
    rows = ["fp"] + schemes[:D16.batch_schemes_for_rows(a.rows)]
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
        res = dict(oom=False, window=f"wmt24pp_qwen_nobos_{lang}_{wi}", tokens=len(seq), tokens_ids_meta=ntok,
                   rows=a.rows, batch_rows=len(rows), split=bool(a.split), gpu_names=gpus,
                   peak_memory_allocated=peaks, peak_gb={k: round(v / 1e9, 3) for k, v in peaks.items()},
                   device=a.device)
    except torch.cuda.OutOfMemoryError as e:
        res = dict(oom=True, window=f"wmt24pp_qwen_nobos_{lang}_{wi}", tokens=len(seq), rows=a.rows,
                   split=bool(a.split), error=str(e)[:300])
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return res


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
            curves = {L: (C @ w[m][lang][f"u{L}"]["kl"]) / denom(w[m][lang][f"u{L}"]) for L in LEVELS}
            out[m][lang] = D16.delta_from_curves(curves, target=target, levels=LEVELS, clip=(-1.0, 2.0))
    return out


def ci(arr):
    return D16.ci(arr)


def nll_total(w, model, lang):
    return float(-w[model][lang]["fp"]["lp"].sum())


def da21_rule(qDE, qFR, qM):
    if qM["hi"] is not None and qM["hi"] < 0.12:
        return "не повторено"
    if qDE["lo"] is not None and qDE["lo"] > 0 and qFR["lo"] is not None and qFR["lo"] > 0:
        return "повторено"
    return "невизначено"


def verdict_da21(dirs: dict, b=B, log=print):
    reasons = []
    if set(dirs.keys()) != set(DIR_KEYS):
        return dict(gates=dict(passed=False, reasons=[f"dirs keys must be {list(DIR_KEYS)}, got {sorted(dirs)}"]))
    reasons += check_ids()
    loaded, metas = {}, {}
    hwset = set()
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
            if m.get("ids_group") != IDS_GROUP:
                reasons.append(f"{name}: ids_group {m.get('ids_group')} != {IDS_GROUP}")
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
            for lang in LANGS9:
                if lang not in w or "fp" not in w[lang] or "u16" not in w[lang]:
                    reasons.append(f"missing {name} {corpus} {lang}")
                    continue
                if any(f"u{L}" not in w[lang] for L in LEVELS):
                    reasons.append(f"missing scheme {name} {corpus} {lang}")
                    continue
                if any(len(w[lang][f"u{L}"]["kl"]) != 32 for L in LEVELS):
                    reasons.append(f"not 32 windows {name} {corpus} {lang}")
                ks = [w[lang][f"u{L}"]["kl"].sum() for L in LEVELS]
                if not np.isfinite(ks).all() or not all(np.diff(ks) < 0):
                    reasons.append(f"KL not falling/finite {name} {corpus} {lang}")
    # tokens of every window identical across all three models and languages
    for corpus in ("ntrex", "wmt24pp"):
        ref = loaded.get(("qwen3-8b", corpus))
        if ref is not None:
            for name in DIR_KEYS:
                w = loaded.get((name, corpus))
                if w is None:
                    continue
                for lang in LANGS9:
                    if lang in ref and lang in w and "fp" in ref[lang] and "fp" in w[lang]:
                        if not np.array_equal(ref[lang]["fp"]["n"], w[lang]["fp"]["n"]):
                            reasons.append(f"tokens differ {name} vs base {corpus} {lang}")
    if len(hwset) > 1:
        reasons.append(f"different hardware across models: {sorted(map(str, hwset))}")
    # cross NLL gate on WMT24++
    req = all((m, "wmt24pp") in loaded and all(l in loaded[m, "wmt24pp"] for l in ("deu", "fra"))
              for m in ("qwen3-8b", "qwen3-8b-de", "qwen3-8b-fr"))
    if not req:
        reasons.append("missing WMT24++ data for cross NLL gate")
    else:
        de = loaded["qwen3-8b-de", "wmt24pp"]; fr = loaded["qwen3-8b-fr", "wmt24pp"]
        if not nll_total({0: de}, 0, "deu") < nll_total({0: fr}, 0, "deu"):
            reasons.append("cross NLL gate: NLL(DE,deu) not lower than NLL(FR,deu)")
        if not nll_total({0: fr}, 0, "fra") < nll_total({0: de}, 0, "fra"):
            reasons.append("cross NLL gate: NLL(FR,fra) not lower than NLL(DE,fra)")
    if reasons:
        log("D-A21 GATES FAILED:", reasons)
        return dict(gates=dict(passed=False, reasons=sorted(set(reasons))))
    out = dict(gates=dict(passed=True, reasons=[]), corpora={}, b=b, label=LABEL)
    Cs = corpus_draws(b)
    mDE, lDE, mFR, lFR = "qwen3-8b-de", "deu", "qwen3-8b-fr", "fra"
    for corpus in ("ntrex", "wmt24pp"):
        w = {m: loaded[m, corpus] for m in DIR_KEYS}
        C = Cs[corpus]
        dP = deltas(w, DIR_KEYS, LANGS9, C, "per_token")
        dS = deltas(w, DIR_KEYS, LANGS9, C, "same_text")
        # effect for taught language = cheaper in its own model than in the sibling model
        eDE_p = dP[mFR][lDE] - dP[mDE][lDE]
        eFR_p = dP[mDE][lFR] - dP[mFR][lFR]
        eM_p = 0.5 * (eDE_p + eFR_p)
        eDE_s = dS[mFR][lDE] - dS[mDE][lDE]
        eFR_s = dS[mDE][lFR] - dS[mFR][lFR]
        eM_s = 0.5 * (eDE_s + eFR_s)
        qDE_p, qFR_p, qM_p = ci(eDE_p), ci(eFR_p), ci(eM_p)
        qDE_s, qFR_s, qM_s = ci(eDE_s), ci(eFR_s), ci(eM_s)
        rule = da21_rule(qDE_p, qFR_p, qM_p)
        untaught = ["ukr", "pol", "ces", "bul", "tur", "ell"]
        placebo = {}
        for unit, dlt in (("per_token", dP), ("same_text", dS)):
            pairs = {}
            for i in range(len(untaught)):
                for j in range(i + 1, len(untaught)):
                    x, y = untaught[i], untaught[j]
                    arr = np.abs((dlt[mFR][x] - dlt[mDE][x]) - (dlt[mFR][y] - dlt[mDE][y])) / 2
                    pairs[f"{x}-{y}"] = ci(arr)
            best = max(pairs, key=lambda k: pairs[k]["point"])
            placebo[unit] = dict(max_pair=best, max_point=pairs[best]["point"], max_ci=pairs[best], pairs=pairs)
        against = {}
        for lang, model in ((lDE, mDE), (lFR, mFR)):
            for unit, dlt in (("per_token", dP), ("same_text", dS)):
                against[f"{model}|{unit}|{lang}"] = ci(dlt["qwen3-8b"][lang] - dlt[model][lang])
        no_anchor = {}
        for unit in ("per_token", "same_text"):
            raw = {}
            for lang, own, sib in ((lDE, mDE, mFR), (lFR, mFR, mDE)):
                def kl16(m):
                    d = w[m][lang]["u16"]
                    return (C @ d["kl"]) / (C @ d["n"]) if unit == "per_token" else (C @ d["kl"])
                raw[lang] = 0.5 * np.log2(kl16(sib) / kl16(own))
            no_anchor[unit] = {k: ci(v) for k, v in raw.items()}
            no_anchor[unit]["mean"] = ci(0.5 * (raw[lDE] + raw[lFR]))
        nll_ratios = {
            "DE_deu_over_FR_deu": nll_total(w, mDE, "deu") / nll_total(w, mFR, "deu"),
            "FR_fra_over_DE_fra": nll_total(w, mFR, "fra") / nll_total(w, mDE, "fra"),
            "DE_deu_over_base_deu": nll_total(w, mDE, "deu") / nll_total(w, "qwen3-8b", "deu"),
            "FR_fra_over_base_fra": nll_total(w, mFR, "fra") / nll_total(w, "qwen3-8b", "fra"),
            "base_deu_over_DE_deu": nll_total(w, "qwen3-8b", "deu") / nll_total(w, mDE, "deu"),
            "base_fra_over_FR_fra": nll_total(w, "qwen3-8b", "fra") / nll_total(w, mFR, "fra"),
        }
        out["corpora"][corpus] = dict(
            per_token=dict(langA=qDE_p, langB=qFR_p, mean=qM_p),
            same_text=dict(langA=qDE_s, langB=qFR_s, mean=qM_s),
            verdict=rule, placebo=placebo, against_base=against, without_english=no_anchor,
            nll_ratios=nll_ratios,
        )
        log(f"D-A21 {corpus}: {rule}; per_token mean {qM_p['point']:+.3f} [{qM_p['lo']:+.3f},{qM_p['hi']:+.3f}] "
            f"deu {qDE_p['point']:+.3f} [{qDE_p['lo']:+.3f},{qDE_p['hi']:+.3f}] "
            f"fra {qFR_p['point']:+.3f} [{qFR_p['lo']:+.3f},{qFR_p['hi']:+.3f}]")
    vs = [out["corpora"][c]["verdict"] for c in ("ntrex", "wmt24pp")]
    if any(v == "не повторено" for v in vs):
        out["verdict"] = "не повторено"
    elif all(v == "повторено" for v in vs):
        out["verdict"] = "повторено"
    else:
        out["verdict"] = "невизначено"
    return out


def _write_windows(path, scale_by, languages, nw=32, n=200, nll_factor=None, corpus="ntrex"):
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    nll_factor = nll_factor or {}
    with open(path, "w", encoding="utf-8") as f:
        f.write("corpus,lang,scheme,window,n,kl_sum,lp_fp_sum,p2_sum\n")
        for corp in ("ntrex", "wmt24pp"):
            for lang in languages:
                nn = n
                for wi in range(nw):
                    lp = -2.0 * nn * (nll_factor.get((corp, lang), 1.0) if corp == "wmt24pp" else 1.0)
                    f.write(f"{corp},{lang},fp,{wi},{nn},0,{lp:.6f},{0.3*nn:.6f}\n")
                    for L in LEVELS:
                        scale = 2.0 ** (2.0 * scale_by.get((corp, lang), 0.2))
                        k = math.exp(-2.0 * (math.log2(L) - 4.0)) * scale
                        f.write(f"{corp},{lang},u{L},{wi},{nn},{k*nn:.8f},{lp:.6f},{0.3*nn:.6f}\n")


def _meta(d, eager=1e-5):
    d = pathlib.Path(d); d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps(dict(
        regime="legacy32", split=False, gpu_names=["NVIDIA L4"], gpu_name="NVIDIA L4",
        eager_max_abs_dlp=eager, ids_group=IDS_GROUP,
        info=dict(gpus=["NVIDIA L4"], device="cuda", torch="2.8", transformers="5.14.1"),
        model_dir=str(d / "model"))))


def selftest():
    import tempfile
    ok = True; checks = []
    def rec(name, cond, info=""):
        nonlocal ok
        checks.append(dict(name=name, ok=bool(cond), info=str(info)))
        print(f"selftest {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)
        ok = ok and bool(cond)
    def q(lo, hi):
        return dict(point=(lo + hi) / 2, lo=float(lo), hi=float(hi))
    rec("rule_not_repeated_first", da21_rule(q(0.1, 0.3), q(0.1, 0.3), q(-0.05, 0.11)) == "не повторено")
    rec("rule_repeated", da21_rule(q(0.1, 0.3), q(0.1, 0.3), q(0.1, 0.4)) == "повторено")
    rec("rule_undetermined", da21_rule(q(-0.01, 0.2), q(0.1, 0.3), q(0.1, 0.4)) == "невизначено")
    rec("ids_gate", check_ids() == [], check_ids()[:1])
    tp = json.loads((ROOT / "results/2026-12-25_ds/da21/tokenizer_parity.json").read_text())
    rec("tokenizer_ids_same_all_18", tp["all_same"] and len(tp["files"]) == 18, "")
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td); dirs = {}
        for name in DIR_KEYS:
            d = dirs[name] = td / name; _meta(d)
        # synthetic deltas: DE cheaper by 0.2 on deu, FR cheaper by 0.2 on fra
        for corpus_scale in ("ntrex",):
            for name in DIR_KEYS:
                sc = {}
                for corp in ("ntrex", "wmt24pp"):
                    for lang in LANGS9:
                        if name == "qwen3-8b-de" and lang == "deu": dv = 0.5
                        elif name == "qwen3-8b-fr" and lang == "deu": dv = 0.9
                        elif name == "qwen3-8b-de" and lang == "fra": dv = 0.9
                        elif name == "qwen3-8b-fr" and lang == "fra": dv = 0.5
                        else: dv = 0.2
                        sc[(corp, lang)] = dv
                nf = {}
                if name == "qwen3-8b-de": nf[("wmt24pp", "deu")] = 0.9
                if name == "qwen3-8b-fr": nf[("wmt24pp", "fra")] = 0.9
                if name == "qwen3-8b-fr": nf[("wmt24pp", "deu")] = 1.0
                if name == "qwen3-8b-de": nf[("wmt24pp", "fra")] = 1.0
                _write_windows(dirs[name] / "windows.csv", sc, LANGS9, nll_factor=nf)
        # corrupt cross NLL: make DE and FR equal on deu -> gate fails no numbers
        res = verdict_da21(dirs, b=30, log=lambda *x: None)
        rec("synthetic_gates_pass", res["gates"]["passed"], res["gates"]["reasons"][:2])
        rec("synthetic_repeated", res.get("verdict") == "повторено", res.get("verdict"))
        # corrupt token equality
        p = dirs["qwen3-8b-fr"] / "windows.csv"
        lines = p.read_text().splitlines(); out = [lines[0]]
        for line in lines[1:]:
            parts = line.split(",")
            if parts[0] == "ntrex" and parts[1] == "pol" and parts[3] == "0":
                parts[4] = str(int(parts[4]) + 1)
            out.append(",".join(parts))
        p.write_text("\n".join(out) + "\n")
        r2 = verdict_da21(dirs, b=10, log=lambda *x: None)
        rec("tokens_differ_gate_caught", not r2["gates"]["passed"] and any("tokens differ" in x for x in r2["gates"]["reasons"]), r2["gates"]["reasons"][:1])
        # restore file; cross NLL failure must fail with no numbers
        # rewrite all files cleanly
        for name in DIR_KEYS:
            sc = {}
            for corp in ("ntrex", "wmt24pp"):
                for lang in LANGS9:
                    if name == "qwen3-8b-de" and lang == "deu": dv = 0.5
                    elif name == "qwen3-8b-fr" and lang == "deu": dv = 0.9
                    elif name == "qwen3-8b-de" and lang == "fra": dv = 0.9
                    elif name == "qwen3-8b-fr" and lang == "fra": dv = 0.5
                    else: dv = 0.2
                    sc[(corp, lang)] = dv
            nf = {}
            if name == "qwen3-8b-de": nf[("wmt24pp", "deu")] = 0.9
            if name == "qwen3-8b-fr": nf[("wmt24pp", "fra")] = 0.9
            _write_windows(dirs[name] / "windows.csv", sc, LANGS9, nll_factor=nf)
        # corrupt cross NLL: FR gets much lower lp on deu than DE -> NLL(DE,deu) < NLL(FR,deu) fails
        pfr = dirs["qwen3-8b-fr"] / "windows.csv"
        lns = pfr.read_text().splitlines(); outl = [lns[0]]
        for line in lns[1:]:
            parts = line.split(",")
            if parts[0] == "wmt24pp" and parts[1] == "deu":
                parts[6] = f"{float(parts[6]) * 0.8:.6f}"
            outl.append(",".join(parts))
        pfr.write_text("\n".join(outl) + "\n")
        rnl = verdict_da21(dirs, b=10, log=lambda *x: None)
        rec("cross_nll_gate_caught", not rnl["gates"]["passed"] and any("cross NLL" in x for x in rnl["gates"]["reasons"]) and "corpora" not in rnl,
            rnl["gates"]["reasons"][:1])
        # restore clean FR, then remove all ell rows from krikri? qwen fr model -> missing language
        for name in DIR_KEYS:
            sc = {}
            for corp in ("ntrex", "wmt24pp"):
                for lang in LANGS9:
                    if name == "qwen3-8b-de" and lang == "deu": dv = 0.5
                    elif name == "qwen3-8b-fr" and lang == "deu": dv = 0.9
                    elif name == "qwen3-8b-de" and lang == "fra": dv = 0.9
                    elif name == "qwen3-8b-fr" and lang == "fra": dv = 0.5
                    else: dv = 0.2
                    sc[(corp, lang)] = dv
            nf = {}
            if name == "qwen3-8b-de": nf[("wmt24pp", "deu")] = 0.9
            if name == "qwen3-8b-fr": nf[("wmt24pp", "fra")] = 0.9
            _write_windows(dirs[name] / "windows.csv", sc, LANGS9, nll_factor=nf)
        rpass = verdict_da21(dirs, b=10, log=lambda *x: None)
        rec("eng_not_in_placebo", all("eng" not in k.split("-") for unit in ("per_token", "same_text")
            for k in rpass["corpora"]["ntrex"]["placebo"][unit]["pairs"]) and
            len(rpass["corpora"]["ntrex"]["placebo"]["per_token"]["pairs"]) == 15, "")
        pde = dirs["qwen3-8b-de"] / "windows.csv"
        keep = [ln for ln in pde.read_text().splitlines() if not (ln.startswith("ntrex,ell,"))]
        pde.write_text("\n".join(keep) + "\n")
        rmiss = verdict_da21(dirs, b=10, log=lambda *x: None)
        rec("missing_language_gate_caught", not rmiss["gates"]["passed"] and any("missing qwen3-8b-de ntrex ell" in x for x in rmiss["gates"]["reasons"]),
            rmiss["gates"]["reasons"][:1])
    print(f"selftest RESULT: {'PASS' if ok else 'FAIL'} ({sum(c['ok'] for c in checks)}/{len(checks)} checks)")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    sub.add_parser("check-ids")
    m = sub.add_parser("measure")
    m.add_argument("--model-dir", required=True); m.add_argument("--out", required=True); m.add_argument("--run-name", required=True)
    m.add_argument("--corpora", default="ntrex:eng,deu,fra,pol,ces,bul,tur,ell,ukr;wmt24pp:eng,deu,fra,pol,ces,bul,tur,ell,ukr")
    m.add_argument("--schemes", default="u8,u11,u16,u23,u32,u64")
    m.add_argument("--device", default="cuda"); m.add_argument("--threads", type=int, default=0)
    m.add_argument("--eager-windows", type=int, default=2); m.add_argument("--rot-pre", type=int, default=0); m.add_argument("--rot-seed", type=int, default=0)
    m.add_argument("--ids-group", default=IDS_GROUP); m.add_argument("--rows", type=int, default=3); m.add_argument("--split", action="store_true")
    mp = sub.add_parser("memory-probe")
    mp.add_argument("--model-dir", required=True); mp.add_argument("--device", default="cuda"); mp.add_argument("--threads", type=int, default=0)
    mp.add_argument("--rows", type=int, default=3); mp.add_argument("--split", action="store_true")
    v = sub.add_parser("verdict")
    v.add_argument("--dirs", required=True, help="qwen3-8b=DIR,qwen3-8b-de=DIR,qwen3-8b-fr=DIR")
    v.add_argument("--out", required=True); v.add_argument("--draws", type=int, default=B)
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest())
    elif a.cmd == "check-ids":
        r = check_ids(); print(json.dumps(r, ensure_ascii=False, indent=1)); sys.exit(1 if r else 0)
    elif a.cmd == "measure":
        measure_cmd(a)
    elif a.cmd == "memory-probe":
        memory_probe_cmd(a)
    elif a.cmd == "verdict":
        dirs = dict(x.split("=", 1) for x in a.dirs.split(","))
        res = verdict_da21(dirs, b=a.draws, log=print)
        pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
