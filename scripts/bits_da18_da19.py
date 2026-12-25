#!/usr/bin/env python3
"""D-A18 (second 9B base) and D-A19 (siblings under two other rotations), PLAN §22-§23.

Subcommands:
  measure       legacy32 cache measurement wrapper (rotation flags --rot-pre/--rot-seed)
  verdict       D-A18: pretrained vs instruct Gemma-2-9B base, MamayLM/BgGPT; no-anchor verdict
  verdict-rot   D-A19: Bielik/LeoLM and MamayLM/BgGPT under rot_pre 1 and 2 (and rot 0), stability rule
  memory-probe  one forward on the longest Gemma-2 WMT24++ window (ell window 5) for L4 memory gate
  selftest      CPU synthetic checks, corruptions caught

Analysis reuses the window CSV format and delta/bootstrap helpers of bits_da16.py.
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

import bits_da16 as D16

SEED = 0
LANGS8 = D16.LANGS8
LEVELS = (8, 11, 16, 23, 32, 64)
A18_MODELS = ["pretrained", "instruct", "mamaylm-9b", "bggpt-9b"]
PAIR_AI = {"mamaylm-9b": "ukr", "bggpt-9b": "bul"}
PAIRS_ROT = {
    "7b": {"bielik-7b": "pol", "leolm-7b": "deu"},
    "9b": {"mamaylm-9b": "ukr", "bggpt-9b": "bul"},
}


def ci_boot(arr):
    arr = np.asarray(arr, float)
    good = arr[1:][np.isfinite(arr[1:])]
    return dict(point=float(arr[0]), lo=float(np.percentile(good, 2.5)) if len(good) else None,
                hi=float(np.percentile(good, 97.5)) if len(good) else None, nan=int((~np.isfinite(arr[1:])).sum()))


def load_meta(d):
    return json.loads((pathlib.Path(d) / "meta.json").read_text(encoding="utf-8"))


def _hw(m):
    info = m.get("info", {})
    return (tuple(info.get("gpus", [])) or (info.get("device"),), m.get("gpu_name"), info.get("torch"), info.get("transformers"))


def measure_cmd(a):
    corpora = D16.parse_corpora(a.corpora)
    schemes = [x for x in (a.schemes or "u8,u11,u16,u23,u32,u64").split(",") if x]
    D16.measure_model(a.model_dir, a.out, a.run_name, corpora, schemes, stage="cache", device=a.device,
                      regime="legacy32", threads=a.threads, eager_windows=a.eager_windows,
                      rot_pre=a.rot_pre, rot_seed=a.rot_seed, log=print)


# ---------------------------------------------------------------- D-A18
def no_anchor_effect(base_w, model_w, lang, C):
    b = base_w[lang]["u16"]; m = model_w[lang]["u16"]
    kb = (C @ b["kl"]) / (C @ b["n"])
    km = (C @ m["kl"]) / (C @ m["n"])
    return 0.5 * np.log2(kb / km)


def verdict_a18(dirs: dict, l40s_path=None, b=10000, log=print):
    """D-A18 with gates first; verdict uses 1/2 log2(KL_base/KL_model) at u16, no clipping."""
    out = dict(gates={}, corpora={}, b=b)
    reasons = []
    loaded = {}
    metas = {}
    for corpus in ("ntrex", "wmt24pp"):
        for name, d in dirs.items():
            try:
                m = load_meta(d)
                w = D16.load_windows(pathlib.Path(d) / "windows.csv", corpus)
            except Exception as e:
                reasons.append(f"{name}/{corpus}: cannot load ({e})")
                continue
            metas.setdefault(name, m)
            if m.get("eager_max_abs_dlp", 0.0) >= 1e-3:
                reasons.append(f"eager gate {name}: {m['eager_max_abs_dlp']}")
            if m.get("rot_pre", 0) != 0 or m.get("rot_seed", 0) != 0:
                reasons.append(f"rotation meta is not rot_pre=0/rot_seed=0 for D-A18: {name}")
            loaded[name, corpus] = w
            for lang in LANGS8:
                if lang not in w or "fp" not in w[lang]:
                    reasons.append(f"missing {name} {corpus} {lang}")
                    continue
                ks = [w[lang][f"u{L}"]["kl"].sum() for L in LEVELS]
                if not all(np.diff(ks) < 0):
                    reasons.append(f"KL not falling {name} {corpus} {lang}")
    if len(metas) == len(dirs):
        hws = {name: _hw(m) for name, m in metas.items()}
        if len(set(hws.values())) > 1:
            reasons.append(f"different GPU/versions/card: {sorted(map(str, set(hws.values())))}")
    # tokens pretrained == instruct == adapted for every window; NLL gate on WMT24++
    for corpus in ("ntrex", "wmt24pp"):
        base_ref = loaded.get(("pretrained", corpus)) or loaded.get(("instruct", corpus))
        if base_ref is not None:
            for name in dirs:
                w = loaded.get((name, corpus))
                if w is None:
                    continue
                for lang in LANGS8:
                    if lang in base_ref and lang in w:
                        if not np.array_equal(base_ref[lang]["fp"]["n"], w[lang]["fp"]["n"]):
                            reasons.append(f"tokens differ {name} vs pretrained {corpus} {lang}")
    if all(("instruct", "wmt24pp") in loaded and (m, "wmt24pp") in loaded for m in ("mamaylm-9b", "bggpt-9b")):
        wi = loaded["instruct", "wmt24pp"]
        wp = loaded["pretrained", "wmt24pp"]
        if not D16.nll_corpus(wp, "eng") < D16.nll_corpus(wi, "eng"):
            reasons.append("NLL gate: pretrained English NLL not lower than instruct")
        for m, taught in PAIR_AI.items():
            wm = loaded[m, "wmt24pp"]
            sib = "bggpt-9b" if m == "mamaylm-9b" else "mamaylm-9b"
            ws = loaded[sib, "wmt24pp"]
            if not D16.nll_corpus(wm, taught) < D16.nll_corpus(wi, taught):
                reasons.append(f"NLL gate: {m} {taught} not lower than instruct")
            if not D16.nll_corpus(wm, taught) < D16.nll_corpus(ws, taught):
                reasons.append(f"NLL gate: {m} {taught} not lower than sibling")
    if reasons:
        log("D-A18 GATES FAILED:", reasons)
        return dict(gates=dict(passed=False, reasons=sorted(set(reasons))))
    out["gates"] = dict(passed=True, reasons=[])
    for corpus in ("ntrex", "wmt24pp"):
        C = D16.windows_draws(32, b, seed=SEED)
        w = {name: loaded[name, corpus] for name in dirs}
        deltas = D16.delta_point_and_boot(w, list(dirs), [l for l in LANGS8 if l in w["instruct"]], C, prefix="u")
        tres = {}
        for base in ("pretrained", "instruct"):
            for m, taught in PAIR_AI.items():
                eff = no_anchor_effect(w[base], w[m], taught, C)
                q = ci_boot(eff)
                anc = deltas[base][taught] - deltas[m][taught]
                qa = ci_boot(anc)
                verdict = "подешевшала" if q["lo"] > 0 else "подорожчала" if q["hi"] < 0 else "не встановлено"
                tres[f"{base}|{m}|{taught}"] = dict(no_anchor=q, verdict=verdict, with_anchor=qa,
                                                    nll_ratio_model_over_pretrained=D16.nll_corpus(w[m], taught) /
                                                    max(D16.nll_corpus(w["pretrained"], taught), 1e-30))
                log(f"D-A18 {corpus} {base} {m} {taught}: no-anchor {q['point']:+.3f} [{q['lo']:+.3f},{q['hi']:+.3f}] {verdict}; "
                    f"with-anchor {qa['point']:+.3f} [{qa['lo']:+.3f},{qa['hi']:+.3f}]")
        # sibling 9B under §15 on this card (with anchor)
        d_m = deltas["mamaylm-9b"]; d_b = deltas["bggpt-9b"]
        e_uk = d_b["ukr"] - d_m["ukr"]; e_bg = d_m["bul"] - d_b["bul"]
        e_mean = 0.5 * (e_uk + e_bg)
        sib = dict(ukr=ci_boot(e_uk), bul=ci_boot(e_bg), mean=ci_boot(e_mean))
        s_hi = sib["mean"]["hi"]
        sib_verdict = ("не повторено" if s_hi is not None and s_hi < 0.12 else
                       "повторено" if sib["ukr"]["lo"] > 0 and sib["bul"]["lo"] > 0 else "невизначено")
        l40s = None
        if l40s_path and pathlib.Path(l40s_path).exists():
            old = json.loads(pathlib.Path(l40s_path).read_text(encoding="utf-8"))
            key = f"9b {corpus}"
            if key in old:
                l40s = dict(verdict=old[key].get("verdict"), numbers={k: old[key].get(k) for k in ("ukr", "bul", "mean")})
        disagree = bool(l40s and l40s.get("verdict") and l40s["verdict"] != sib_verdict)
        out["corpora"][corpus] = dict(results=tres, sibling_l4=sib, sibling_l4_verdict=sib_verdict,
                                      sibling_l40s=l40s, sibling_verdict_disagrees=disagree)
        log(f"D-A18 {corpus} sibling 9B on this card: {sib_verdict} mean {sib['mean']['point']:+.3f} "
            f"[{sib['mean']['lo']:+.3f},{sib['mean']['hi']:+.3f}]"
            + (f" | L40S {l40s['verdict']} DISAGREES" if disagree else ""))
    # summary against pretrained: both languages/models "подешевшала" on both corpora
    def combined(base, m):
        vs = [out["corpora"][c]["results"][f"{base}|{m}|{PAIR_AI[m]}"]["verdict"] for c in ("ntrex", "wmt24pp")]
        if all(v == "подешевшала" for v in vs):
            return "подешевшала"
        if any(v == "подорожчала" for v in vs):
            return "подорожчала"
        return "не встановлено"
    vpre = {m: combined("pretrained", m) for m in PAIR_AI}
    if all(v == "подешевшала" for v in vpre.values()):
        out["summary_pre"] = "на 9B спад є і проти pretrained бази"
    elif any(v == "подешевшала" for v in vpre.values()):
        which = [m for m, v in vpre.items() if v == "подешевшала"]
        out["summary_pre"] = "лише в " + ", ".join(which)
    else:
        out["summary_pre"] = "проти pretrained бази спаду немає: " + json.dumps(vpre, ensure_ascii=False)
    out["verdicts_pre"] = vpre
    log("D-A18 summary:", out["summary_pre"])
    return out


# ---------------------------------------------------------------- D-A19 rotations
def verdict_rot(manifest: dict, pair: str, b=10000, log=print):
    """manifest: {"pair":..., "models": {model: {"lang": taught_lang, "dirs": {"0":dir0,"1":dir1,"2":dir2}}}}."""
    out = dict(pair=pair, gates={}, corpora={}, b=b)
    reasons = []
    spec = PAIRS_ROT[pair]
    if set(manifest["models"].keys()) != set(spec.keys()):
        reasons.append(f"wrong models for pair {pair}: {list(manifest['models'])}")
        out["gates"] = dict(passed=False, reasons=reasons)
        return out
    loaded, metas = {}, {}
    for model, info in manifest["models"].items():
        for k in ("0", "1", "2"):
            d = info["dirs"][k]
            try:
                m = load_meta(d)
            except Exception as e:
                reasons.append(f"{model}/{k}: meta missing ({e})")
                continue
            metas[model, k] = m
            if k == "0":
                if m.get("rot_pre", 0) != 0 or m.get("rot_seed", 0) != 0:
                    reasons.append(f"{model} rot0 meta is not rot_pre=0/rot_seed=0")
            else:
                if m.get("rot_pre") != int(k) or m.get("rot_seed", 0) != 0:
                    reasons.append(f"{model} rot{k} meta has rot_pre={m.get('rot_pre')} rot_seed={m.get('rot_seed')} (need {k}, 0)")
            if m.get("eager_max_abs_dlp", 0.0) >= 1e-3:
                reasons.append(f"eager gate {model}/{k}: {m['eager_max_abs_dlp']}")
            for corpus in ("ntrex", "wmt24pp"):
                try:
                    w = D16.load_windows(pathlib.Path(d) / "windows.csv", corpus)
                except Exception as e:
                    reasons.append(f"{model}/{k}/{corpus}: cannot load ({e})")
                    continue
                loaded[model, k, corpus] = w
                for lang in ("eng", info["lang"], spec[[m for m in spec if m != model][0]]):
                    if lang in w:
                        ks = [w[lang][f"u{L}"]["kl"].sum() for L in LEVELS]
                        if not all(np.diff(ks) < 0):
                            reasons.append(f"KL not falling {model}/{k}/{corpus}/{lang}")
    if not reasons:
        # same card across all rotations/models (especially 9B remeasured rot0 in one session)
        hws = {key: _hw(m) for key, m in metas.items()}
        if len(set(hws.values())) > 1:
            reasons.append(f"different GPU/versions/card across rotations: {sorted(map(str, set(hws.values())))}")
        if pair == "7b" and any("L4" not in str(h[0]) for h in hws.values()):
            reasons.append("7B D-A19 must be measured on L4")
    if reasons:
        log("D-A19 GATES FAILED:", reasons)
        return dict(gates=dict(passed=False, reasons=sorted(set(reasons))))
    out["gates"] = dict(passed=True, reasons=[])
    models = list(spec.keys())
    mA, mB = models
    lA, lB = spec[mA], spec[mB]
    for corpus in ("ntrex", "wmt24pp"):
        C = D16.windows_draws(32, b, seed=SEED)
        langset = ["eng", lA, lB]
        effs = {}
        for k in ("0", "1", "2"):
            w = {mA: loaded[mA, k, corpus], mB: loaded[mB, k, corpus]}
            d = D16.delta_point_and_boot(w, models, langset, C, prefix="u")
            eA = d[mB][lA] - d[mA][lA]
            eB = d[mA][lB] - d[mB][lB]
            em = 0.5 * (eA + eB)
            qA, qB, qM = ci_boot(eA), ci_boot(eB), ci_boot(em)
            verdict = ("не повторено" if qM["hi"] is not None and qM["hi"] < 0.12 else
                       "повторено" if qA["lo"] > 0 and qB["lo"] > 0 else "невизначено")
            effs[k] = dict(langA=qA, langB=qB, mean=qM, verdict=verdict, boot_mean=em)
            log(f"D-A19 {pair} {corpus} rot{k}: {verdict} mean {qM['point']:+.3f} [{qM['lo']:+.3f},{qM['hi']:+.3f}]")
        work = {}
        for k in ("1", "2"):
            work[k] = dict(max_abs_diff_vs_rot0=float(np.max(np.abs(effs[k]["boot_mean"] - effs["0"]["boot_mean"]))),
                           mean_three=ci_boot((effs["0"]["boot_mean"] + effs["1"]["boot_mean"] + effs["2"]["boot_mean"]) / 3.0))
        # stability rule across both corpora
        bad = [(k, corpus) for k in ("1", "2") if effs[k]["verdict"] == "не повторено"]
        und = [(k, corpus) for k in ("1", "2") if effs[k]["verdict"] == "невизначено"]
        if bad:
            stability = "не повторено: " + ", ".join(f"обертання {k} на {c}" for k, c in bad)
        elif not und and all(effs[k]["verdict"] == "повторено" for k in ("1", "2")):
            stability = "стійко до обертання"
        else:
            stability = "невизначено для обертання " + ",".join(str(k) for k, _ in und)
        out["corpora"][corpus] = dict(rotations={k: {kk: vv for kk, vv in v.items() if kk != "boot_mean"} for k, v in effs.items()},
                                      comparisons=work, stability=stability, models={mA: lA, mB: lB})
        log(f"D-A19 {pair} {corpus} stability: {stability}")
    bads = [f"{c}: {out['corpora'][c]['stability']}" for c in ("ntrex", "wmt24pp")
            if "не повторено" in out["corpora"][c]["stability"]]
    if bads:
        out["stability"] = "не повторено (" + "; ".join(bads) + ")"
    elif all(out["corpora"][c]["stability"] == "стійко до обертання" for c in ("ntrex", "wmt24pp")):
        out["stability"] = "стійко до обертання"
    else:
        out["stability"] = "невизначено (" + "; ".join(f"{c}: {out['corpora'][c]['stability']}" for c in ("ntrex", "wmt24pp")) + ")"
    return out


def memory_probe(a):
    import torch
    import bits_measure as BM
    seqs, off = BM.read_ids("wmt24pp", "gemma2", "ell", 0)
    seq = seqs[5]  # longest Gemma-2 WMT24++ window (ell, window 5, 719 tokens)
    try:
        runner = BM.HFRunner(a.model_dir, device=a.device, dtype="legacy32", threads=a.threads or None, local_files_only=True, log=print)
        meter = BM.Meter(runner, 64)
        if str(a.device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            meter.window(seq, ["fp", "u16"], BM.MainHook(["fp", "u16"], runner.device))
        peak = torch.cuda.max_memory_allocated() / 1e9 if str(a.device).startswith("cuda") else None
        res = dict(oom=False, window="wmt24pp_ell_5", tokens=len(seq), peak_gb=peak, device=a.device)
    except torch.cuda.OutOfMemoryError as e:
        res = dict(oom=True, window="wmt24pp_ell_5", tokens=len(seq), recommend="A100-40GB", error=str(e)[:200])
    print(json.dumps(res, ensure_ascii=False))
    return res


# ---------------------------------------------------------------- selftest (CPU synthetic windows)
def _write_windows(path, prefix_scale=None, nll=None, nw=32, n=200, tamper_lang=None):
    """Write synthetic windows.csv for corpora ntrex/wmt24pp all 8 langs with monotone u8..u64 curves."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prefix_scale = prefix_scale or {}
    nll = nll or {}
    with open(path, "w", encoding="utf-8") as f:
        f.write("corpus,lang,scheme,window,n,kl_sum,lp_fp_sum,p2_sum\n")
        for corpus in ("ntrex", "wmt24pp"):
            for lang in LANGS8:
                scale = prefix_scale.get(lang, 1.0)
                nllv = nll.get(lang, 2.0)
                for wi in range(nw):
                    nn = n + (wi % 3)
                    if tamper_lang == lang and wi == 0:
                        nn += 1
                    lp = -nllv * nn
                    f.write(f"{corpus},{lang},fp,{wi},{nn},0,{lp:.6f},{0.3*nn:.6f}\n")
                    for L in LEVELS:
                        k = math.exp(-2.0 * (math.log2(L) - 4.0)) * scale
                        f.write(f"{corpus},{lang},u{L},{wi},{nn},{k*nn:.8f},{lp:.6f},{0.3*nn:.6f}\n")


def _meta(d, rot_pre=0, gpu="NVIDIA L4", eager=1e-5, torch_v="2.8", tf_v="4.57"):
    d = pathlib.Path(d); d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps(dict(rot_pre=rot_pre, rot_seed=0, eager_max_abs_dlp=eager,
        gpu_name=gpu, info=dict(gpus=[gpu], device="cuda", torch=torch_v, transformers=tf_v), model_dir=str(d / "model"))))


def selftest():
    import tempfile
    ok = True
    checks = []

    def rec(name, cond, info=""):
        nonlocal ok
        checks.append(dict(name=name, ok=bool(cond), info=str(info)))
        print(f"selftest {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)
        ok = ok and bool(cond)

    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        # D-A18 synthetic: four models, both corpora; adapted taught language cheaper than both bases
        dirs = {}
        for m in A18_MODELS:
            d = td / "a18" / m
            dirs[m] = d
            nll = {"eng": 2.0}
            scale = {}
            if m == "instruct":
                nll.update(ukr=2.5, bul=2.5)
            elif m == "pretrained":
                nll["eng"] = 1.8
                nll.update(ukr=2.6, bul=2.6)
            elif m == "mamaylm-9b":
                nll.update(ukr=1.9, bul=2.4)
                scale.update(ukr=0.65, bul=0.95)
            elif m == "bggpt-9b":
                nll.update(ukr=2.4, bul=1.9)
                scale.update(ukr=0.95, bul=0.65)
            _write_windows(d / "windows.csv", prefix_scale=scale, nll=nll)
            _meta(d)
        res = verdict_a18(dirs, b=100, log=lambda *x: None)
        rec("a18_gates_pass", res["gates"]["passed"], res["gates"]["reasons"])
        rec("a18_summary_both_pretrained", res.get("summary_pre") == "на 9B спад є і проти pretrained бази",
            res.get("summary_pre"))
        rec("a18_all_podeshevshala", all(v == "подешевшала" for base in ("pretrained", "instruct")
            for c in ("ntrex", "wmt24pp") for k, v in res["corpora"][c]["results"].items()
            if k.startswith(base) and True for v in [v["verdict"]]))
        # corrupt gates: wrong GPU, tokens pretrained!=instruct, NLL, eager
        _meta(dirs["bggpt-9b"], gpu="NVIDIA A100")
        rb = verdict_a18(dirs, b=10, log=lambda *x: None)
        rec("a18_different_gpu_caught", not rb["gates"]["passed"] and "corpora" not in rb, rb["gates"]["reasons"][:1])
        _meta(dirs["bggpt-9b"])
        _write_windows(dirs["mamaylm-9b"] / "windows.csv", prefix_scale={"ukr": 0.65, "bul": 0.95},
                       nll={"eng": 2.0, "ukr": 1.9, "bul": 2.4}, tamper_lang="ukr")
        rt = verdict_a18(dirs, b=10, log=lambda *x: None)
        rec("a18_token_mismatch_caught", not rt["gates"]["passed"] and "corpora" not in rt, rt["gates"]["reasons"][:1])
        _write_windows(dirs["mamaylm-9b"] / "windows.csv", prefix_scale={"ukr": 0.65, "bul": 0.95},
                       nll={"eng": 2.0, "ukr": 2.7, "bul": 2.4})
        rn = verdict_a18(dirs, b=10, log=lambda *x: None)
        rec("a18_nll_gate_caught", not rn["gates"]["passed"] and "corpora" not in rn, rn["gates"]["reasons"][:1])
        _write_windows(dirs["mamaylm-9b"] / "windows.csv", prefix_scale={"ukr": 0.65, "bul": 0.95},
                       nll={"eng": 2.0, "ukr": 1.9, "bul": 2.4})
        _meta(dirs["instruct"], eager=0.01)
        re_ = verdict_a18(dirs, b=10, log=lambda *x: None)
        rec("a18_eager_gate_caught", not re_["gates"]["passed"] and "corpora" not in re_, re_["gates"]["reasons"][:1])
        _meta(dirs["instruct"])
        # L40S disagreement flag
        l40s = td / "l40s.json"
        l40s.write_text(json.dumps({"9b ntrex": {"verdict": "не повторено"}, "9b wmt24pp": {"verdict": "не повторено"}}))
        rl = verdict_a18(dirs, l40s_path=l40s, b=20, log=lambda *x: None)
        rec("a18_l40s_disagreement_reported", rl["corpora"]["ntrex"]["sibling_verdict_disagrees"] is True)

        # D-A19 synthetic: pair 7b, three rotations all repeated; corrupt meta/rule cases
        base = td / "a19"
        manifest = {"pair": "7b", "models": {}}
        for model, taught, base_scale in (("bielik-7b", "pol", {"pol": 0.65, "deu": 0.95}),
                                          ("leolm-7b", "deu", {"pol": 0.95, "deu": 0.65})):
            md = {}
            for k in ("0", "1", "2"):
                d = base / model / f"rot{k}"
                _write_windows(d / "windows.csv", prefix_scale=base_scale)
                _meta(d, rot_pre=int(k), gpu="NVIDIA L4")
                md[k] = str(d)
            manifest["models"][model] = dict(lang=taught, dirs=md)
        r19 = verdict_rot(manifest, "7b", b=50, log=lambda *x: None)
        rec("a19_gates_pass", r19["gates"]["passed"], r19["gates"]["reasons"])
        rec("a19_stable_rule", r19["stability"] == "стійко до обертання", r19["stability"])
        # wrong rot_pre meta in rotation 1 must stop before numbers
        mp = base / "bielik-7b" / "rot1" / "meta.json"
        mm = json.loads(mp.read_text())
        mm["rot_pre"] = 0
        mp.write_text(json.dumps(mm))
        rb = verdict_rot(manifest, "7b", b=10, log=lambda *x: None)
        rec("a19_wrong_rot_pre_caught", not rb["gates"]["passed"] and "corpora" not in rb, rb["gates"]["reasons"][:1])
        _meta(base / "bielik-7b" / "rot1", rot_pre=1)
        # rotation 2 with tiny/negative effect -> not repeated with rotation number
        _write_windows(base / "bielik-7b" / "rot2" / "windows.csv", prefix_scale={"pol": 1.5, "deu": 0.5})
        rn2 = verdict_rot(manifest, "7b", b=50, log=lambda *x: None)
        rec("a19_not_repeated_names_rotation", "не повторено" in rn2["stability"] and "2" in rn2["stability"], rn2["stability"])
        rec("a19_rot_pre_seed_in_meta", all(json.loads((pathlib.Path(v["dirs"][k]) / "meta.json").read_text())["rot_seed"] == 0
            for v in manifest["models"].values() for k in ("0", "1", "2")))
    print(f"selftest RESULT: {'PASS' if ok else 'FAIL'} ({sum(c['ok'] for c in checks)}/{len(checks)} checks)")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    m = sub.add_parser("measure")
    m.add_argument("--model-dir", required=True); m.add_argument("--out", required=True); m.add_argument("--run-name", required=True)
    m.add_argument("--corpora", default="ntrex:eng,ukr,deu,pol,ces,bul,tur,ell;wmt24pp:eng,ukr,deu,pol,ces,bul,tur,ell")
    m.add_argument("--schemes", default="u8,u11,u16,u23,u32,u64")
    m.add_argument("--device", default="cuda"); m.add_argument("--threads", type=int, default=0)
    m.add_argument("--eager-windows", type=int, default=2); m.add_argument("--rot-pre", type=int, default=0); m.add_argument("--rot-seed", type=int, default=0)
    v = sub.add_parser("verdict")
    v.add_argument("--dirs", required=True, help="pretrained=DIR,instruct=DIR,mamaylm-9b=DIR,bggpt-9b=DIR")
    v.add_argument("--l40s-siblings", default=str(ROOT / "results/2026-12-22_support/cache_siblings.json"))
    v.add_argument("--out", required=True); v.add_argument("--draws", type=int, default=10000)
    r = sub.add_parser("verdict-rot")
    r.add_argument("--manifest", required=True); r.add_argument("--pair", choices=("7b", "9b"), required=True)
    r.add_argument("--out", required=True); r.add_argument("--draws", type=int, default=10000)
    mp = sub.add_parser("memory-probe")
    mp.add_argument("--model-dir", required=True); mp.add_argument("--device", default="cuda"); mp.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest())
    elif a.cmd == "measure":
        measure_cmd(a)
    elif a.cmd == "verdict":
        dirs = dict(x.split("=", 1) for x in a.dirs.split(","))
        res = verdict_a18(dirs, a.l40s_siblings, b=a.draws, log=print)
        pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    elif a.cmd == "verdict-rot":
        manifest = json.loads(pathlib.Path(a.manifest).read_text(encoding="utf-8"))
        assert manifest.get("pair") == a.pair, (manifest.get("pair"), a.pair)
        res = verdict_rot(manifest, a.pair, b=a.draws, log=print)
        pathlib.Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    elif a.cmd == "memory-probe":
        memory_probe(a)


if __name__ == "__main__":
    main()
