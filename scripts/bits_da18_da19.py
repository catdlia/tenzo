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
MODEL_IDS_GROUP = {
    "gemma-2-9b": "gemma2", "gemma-2-9b-it": "gemma2", "mamaylm-9b": "gemma2", "bggpt-9b": "gemma2",
    "mamaylm-4b": "gemma3", "bggpt-4b": "gemma3", "gemma-3-4b-pt": "gemma3", "gemma-3-4b-it": "gemma3",
    "bielik-7b": "mistral", "leolm-7b": "mistral", "mistral-7b": "mistral",
    "qra-7b": "llama2", "leolm-llama2-7b": "llama2", "llama-2-7b": "llama2",
    "llama-3.1-8b": "llama3", "pllum-8b": "llama3", "krikri-8b": "krikri",
}


def meta_eager(m, corpus=None, langs=None):
    if "eager_max_abs_dlp" in m:
        return float(m["eager_max_abs_dlp"])
    runs = m.get("runs")
    if isinstance(runs, dict) and runs:
        keys = [f"{corpus}_{l}" for l in langs] if (corpus and langs) else list(runs)
        vals = []
        for k in keys:
            r = runs.get(k)
            if not isinstance(r, dict) or r.get("eager_max_abs_dlp") is None:
                return None
            vals.append(float(r["eager_max_abs_dlp"]))
        if vals:
            return max(vals)
    return None


def meta_rot(m):
    args = m.get("args") if isinstance(m.get("args"), dict) else {}
    rp = m.get("rot_pre", args.get("rot_pre"))
    rs = m.get("rot_seed", args.get("rot_seed"))
    if rp is None or rs is None:
        return None
    return int(rp), int(rs)


def meta_hw(m):
    info = m.get("info", {}) if isinstance(m, dict) else {}
    gpus = info.get("gpus")
    gpu = tuple(gpus) if gpus else ((info.get("device"),) if info.get("device") else ())
    gpu_name = m.get("gpu_name") if isinstance(m, dict) else None
    if not gpu and gpu_name:
        gpu = (gpu_name,)
    if not gpu_name and len(gpu) == 1:
        gpu_name = gpu[0]
    return (gpu, gpu_name, info.get("torch"), info.get("transformers"))


def is_exact_l4(gpu_tuple):
    return len(gpu_tuple) == 1 and str(gpu_tuple[0]).strip() == "NVIDIA L4"


def load_measure_dir(d, corpus):
    d = pathlib.Path(d)
    if (d / "windows.csv").exists():
        return D16.load_windows(d / "windows.csv", corpus)
    # raw bits_measure.py layout: <corpus>_<lang>.csv per language
    out = {}
    files = sorted(d.glob(f"{corpus}_*.csv"))
    if not files:
        raise FileNotFoundError(f"no windows.csv or {corpus}_*.csv in {d}")
    for f in files:
        part = D16.load_windows(f, corpus)
        for lang, bys in part.items():
            out.setdefault(lang, {}).update(bys)
    if not out:
        raise FileNotFoundError(f"no {corpus} rows in {d}")
    return out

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
    group = a.ids_group or MODEL_IDS_GROUP.get(a.run_name) or MODEL_IDS_GROUP.get(pathlib.Path(a.model_dir).name)
    assert group is not None, f"cannot infer ids group for {a.run_name}/{a.model_dir}; pass --ids-group"
    D16.measure_model(a.model_dir, a.out, a.run_name, corpora, schemes, stage="cache", device=a.device,
                      regime="legacy32", threads=a.threads, eager_windows=a.eager_windows,
                      rot_pre=a.rot_pre, rot_seed=a.rot_seed, ids_group=group, rows=a.rows, log=print)


# ---------------------------------------------------------------- D-A18
def no_anchor_effect(base_w, model_w, lang, C):
    b = base_w[lang]["u16"]; m = model_w[lang]["u16"]
    kb = (C @ b["kl"]) / (C @ b["n"])
    km = (C @ m["kl"]) / (C @ m["n"])
    return 0.5 * np.log2(kb / km)


def verdict_a18(dirs: dict, l40s_path=None, l40s_instruct=None, b=10000, log=print):
    """D-A18 with gates first; verdict uses 1/2 log2(KL_base/KL_model) at u16, no clipping."""
    reasons = []
    if set(dirs.keys()) != set(A18_MODELS):
        return dict(gates=dict(passed=False, reasons=[f"dirs keys must be {A18_MODELS}, got {sorted(dirs)}"]))
    loaded, metas = {}, {}
    for corpus in ("ntrex", "wmt24pp"):
        for name, d in dirs.items():
            try:
                m = load_meta(d)
                w = load_measure_dir(d, corpus)
            except Exception as e:
                reasons.append(f"{name}/{corpus}: cannot load ({e})")
                continue
            metas.setdefault(name, m)
            eg = meta_eager(m, corpus, LANGS8)
            if eg is None:
                reasons.append(f"eager gate missing in meta: {name}")
            elif eg >= 1e-3:
                reasons.append(f"eager gate {name}: {eg}")
            mr = meta_rot(m)
            if mr != (0, 0):
                reasons.append(f"rotation meta is not rot_pre=0/rot_seed=0 for D-A18: {name} ({mr})")
            ig = m.get("ids_group")
            if ig != "gemma2":
                reasons.append(f"ids_group {ig} != gemma2 for {name}")
            if m.get("gpu_name") is None and not m.get("info", {}).get("gpus"):
                reasons.append(f"GPU name missing in meta: {name}")
            loaded[name, corpus] = w
            for lang in LANGS8:
                if lang not in w or "fp" not in w[lang]:
                    reasons.append(f"missing {name} {corpus} {lang}")
                    continue
                if "u16" not in w[lang]:
                    reasons.append(f"missing u16 {name} {corpus} {lang}")
                    continue
                ks = [w[lang][f"u{L}"]["kl"].sum() for L in LEVELS]
                if not all(np.diff(ks) < 0):
                    reasons.append(f"KL not falling {name} {corpus} {lang}")
    if len(metas) == len(dirs):
        hws = {name: meta_hw(m) for name, m in metas.items()}
        if any(None in (h[2], h[3]) for h in hws.values()) or not all(h[0] for h in hws.values()):
            reasons.append(f"incomplete hardware meta: {hws}")
        elif len(set(hws.values())) > 1:
            reasons.append(f"different GPU/versions/card: {sorted(map(str, set(hws.values())))}")
    # tokens equal in all four models, every window/language
    for corpus in ("ntrex", "wmt24pp"):
        ref = loaded.get(("pretrained", corpus)) or loaded.get(("instruct", corpus))
        if ref is not None:
            for name in dirs:
                w = loaded.get((name, corpus))
                if w is None:
                    continue
                for lang in LANGS8:
                    if lang in ref and lang in w and "fp" in ref[lang] and "fp" in w[lang]:
                        if not np.array_equal(ref[lang]["fp"]["n"], w[lang]["fp"]["n"]):
                            reasons.append(f"tokens differ {name} vs base {corpus} {lang}")
    # NLL gate on WMT24++
    req = all((m, "wmt24pp") in loaded and all(l in loaded[m, "wmt24pp"] and "fp" in loaded[m, "wmt24pp"][l]
              for l in ("eng", "ukr", "bul"))
              for m in ("pretrained", "instruct", "mamaylm-9b", "bggpt-9b"))
    if not req:
        reasons.append("missing pretrained/instruct/mamaylm/bggpt WMT24++ data for NLL gate")
    else:
        wi = loaded["instruct", "wmt24pp"]; wp = loaded["pretrained", "wmt24pp"]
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
    out = dict(gates=dict(passed=True, reasons=[]), corpora={}, b=b, ids_group="gemma2")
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
    def combined(base, m):
        vs = [out["corpora"][c]["results"][f"{base}|{m}|{PAIR_AI[m]}"]["verdict"] for c in ("ntrex", "wmt24pp")]
        if all(v == "подешевшала" for v in vs):
            return "подешевшала"
        if any(v == "подорожчала" for v in vs):
            return "подорожчала"
        return "не встановлено"
    vpre = {m: combined("pretrained", m) for m in PAIR_AI}
    vinst = {m: combined("instruct", m) for m in PAIR_AI}
    if all(v == "подешевшала" for v in vpre.values()):
        out["summary_pre"] = "на 9B спад є і проти pretrained бази"
    elif any(v == "подешевшала" for v in vpre.values()):
        which = [m for m, v in vpre.items() if v == "подешевшала"]
        out["summary_pre"] = "лише в " + ", ".join(which)
    elif all(v == "подешевшала" for v in vinst.values()):
        out["summary_pre"] = "на 9B, як і на 4B, спад видно лише проти instruct-бази; «здешевлює» — лише відносно неї"
    else:
        out["summary_pre"] = ("спаду не видно ні проти pretrained, ні проти instruct: "
                              + json.dumps({"pretrained": vpre, "instruct": vinst}, ensure_ascii=False))
    out["verdicts_pre"] = vpre
    out["verdicts_inst"] = vinst
    if l40s_instruct is not None:
        old = (json.loads(pathlib.Path(l40s_instruct).read_text()) if isinstance(l40s_instruct, (str, pathlib.Path))
               else l40s_instruct)
        out["verdicts_instruct_l40s"] = old
        out["instruct_disagrees_l40s"] = (old is not None and old != vinst)
        if out["instruct_disagrees_l40s"]:
            out["summary_pre"] += " | instruct L4 vs L40S DISAGREE: " + json.dumps(old, ensure_ascii=False)
    log("D-A18 summary:", out["summary_pre"])
    return out

# ---------------------------------------------------------------- D-A19 rotations
def verdict_rot(manifest: dict, pair: str, b=10000, log=print):
    """manifest: {"pair":..., "models": {model: {"lang": taught_lang, "dirs": {"0":dir0,"1":dir1,"2":dir2}}}}."""
    if pair not in PAIRS_ROT:
        return dict(gates=dict(passed=False, reasons=[f"unknown pair {pair}"]))
    spec = PAIRS_ROT[pair]
    if set(manifest.get("models", {}).keys()) != set(spec.keys()):
        return dict(gates=dict(passed=False, reasons=[f"wrong models for pair {pair}: {list(manifest.get('models', {}))}"]))
    reasons = []
    loaded, metas = {}, {}
    for model, info in manifest["models"].items():
        expected_group = MODEL_IDS_GROUP.get(model)
        if info.get("lang") != spec[model]:
            reasons.append(f"manifest lang for {model} is {info.get('lang')}, expected {spec[model]}")
        if set((info.get("dirs") or {}).keys()) != {"0", "1", "2"}:
            reasons.append(f"manifest dirs for {model} must be 0,1,2: {sorted((info.get('dirs') or {}).keys())}")
            continue
        for k in ("0", "1", "2"):
            d = info["dirs"][k]
            try:
                m = load_meta(d)
            except Exception as e:
                reasons.append(f"{model}/{k}: meta missing ({e})")
                continue
            metas[model, k] = m
            mr = meta_rot(m)
            if k == "0":
                if mr != (0, 0):
                    reasons.append(f"{model} rot0 meta is not rot_pre=0/rot_seed=0 ({mr})")
            else:
                if mr != (int(k), 0):
                    reasons.append(f"{model} rot{k} meta has rotation {mr} (need ({k}, 0))")
            other_lang = spec[[mm for mm in spec if mm != model][0]]
            for _corp in ("ntrex", "wmt24pp"):
                eg = meta_eager(m, _corp, ("eng", info["lang"], other_lang))
                if eg is None:
                    reasons.append(f"eager gate missing {model}/{k}/{_corp}")
                elif eg >= 1e-3:
                    reasons.append(f"eager gate {model}/{k}/{_corp}: {eg}")
            ig = m.get("ids_group")
            if expected_group and ig != expected_group:
                reasons.append(f"ids_group {ig} != {expected_group} for {model}/{k}")
            if not meta_hw(m)[0]:
                reasons.append(f"GPU name missing in meta {model}/{k}")
            for corpus in ("ntrex", "wmt24pp"):
                try:
                    w = load_measure_dir(d, corpus)
                except Exception as e:
                    reasons.append(f"{model}/{k}/{corpus}: cannot load ({e})")
                    continue
                loaded[model, k, corpus] = w
                for lang in ("eng", info["lang"], spec[[m for m in spec if m != model][0]]):
                    if lang not in w or "fp" not in w[lang]:
                        reasons.append(f"missing language {lang} {model}/{k}/{corpus}")
                        continue
                    for L in LEVELS:
                        if f"u{L}" not in w[lang]:
                            reasons.append(f"missing u{L} {lang} {model}/{k}/{corpus}")
                    if f"u16" in w[lang]:
                        ks = [w[lang][f"u{L}"]["kl"].sum() for L in LEVELS if f"u{L}" in w[lang]]
                        if len(ks) == len(LEVELS) and not all(np.diff(ks) < 0):
                            reasons.append(f"KL not falling {model}/{k}/{corpus}/{lang}")
    # hardware: exact L4 for 7B; same exact hardware across rotations; 7B rot0 version difference allowed and logged
    if not reasons:
        hws = {key: meta_hw(m) for key, m in metas.items()}
        if any(h[2] is None or h[3] is None for h in hws.values()):
            reasons.append(f"incomplete hardware meta: {list(hws.items())[:2]}")
        else:
            if pair == "9b":
                if len(set(hws.values())) > 1:
                    reasons.append(f"9B rotations must share exact GPU/torch/transformers: {sorted(map(str, set(hws.values())))}")
            else:
                l4_ok = all(is_exact_l4(h[0]) for h in hws.values())
                if not l4_ok:
                    reasons.append(f"7B D-A19 requires exact NVIDIA L4 for all rotations: {sorted({str(h[0]) for h in hws.values()})}")
                k12 = {(model, k): hws[model, k] for model in spec for k in ("1", "2")}
                if len(set(k12.values())) > 1:
                    reasons.append(f"rot1/rot2 must share GPU/torch/transformers: {sorted(map(str, set(k12.values())))}")
        # tokens equal across models and rotations
        for corpus in ("ntrex", "wmt24pp"):
            for lang in ("eng", spec[list(spec)[0]], spec[list(spec)[1]]):
                ref = loaded.get((list(spec)[0], "0", corpus), {}).get(lang, {}).get("fp", {}).get("n")
                if ref is None:
                    continue
                for model in spec:
                    for k in ("0", "1", "2"):
                        w = loaded.get((model, k, corpus))
                        if w is not None and lang in w and "fp" in w[lang]:
                            if not np.array_equal(w[lang]["fp"]["n"], ref):
                                reasons.append(f"tokens differ {model}/{k}/{corpus}/{lang}")
    if reasons:
        log("D-A19 GATES FAILED:", reasons)
        return dict(gates=dict(passed=False, reasons=sorted(set(reasons))))
    out = dict(pair=pair, gates=dict(passed=True, reasons=[]), corpora={}, b=b)
    if pair == "7b":
        hws = {key: meta_hw(m) for key, m in metas.items()}
        ref_hw = hws[list(spec)[0], "1"]
        diffs = []
        for key, h in sorted(hws.items()):
            if key[1] == "0" and h != ref_hw:
                diffs.append(dict(model=key[0], rot0=dict(gpu=h[0], gpu_name=h[1], torch=h[2], transformers=h[3]),
                                  rot12=dict(gpu=ref_hw[0], gpu_name=ref_hw[1], torch=ref_hw[2], transformers=ref_hw[3])))
        out["rot0_version_differences_logged"] = diffs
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
            effs[k] = dict(langA=qA, langB=qB, mean=qM, verdict=verdict, boot_mean=em, boot_A=eA, boot_B=eB)
            log(f"D-A19 {pair} {corpus} rot{k}: {verdict} mean {qM['point']:+.3f} [{qM['lo']:+.3f},{qM['hi']:+.3f}]")
        work = {}
        for k in ("1", "2"):
            work[k] = dict(
                max_abs_diff_vs_rot0=abs(effs[k]["mean"]["point"] - effs["0"]["mean"]["point"]),
                abs_point_diff_langA=abs(effs[k]["langA"]["point"] - effs["0"]["langA"]["point"]),
                abs_point_diff_langB=abs(effs[k]["langB"]["point"] - effs["0"]["langB"]["point"]),
                mean_three=ci_boot((effs["0"]["boot_mean"] + effs["1"]["boot_mean"] + effs["2"]["boot_mean"]) / 3.0),
                diff_vs_rot0=ci_boot(effs[k]["boot_mean"] - effs["0"]["boot_mean"]),
            )
        bad = [(k, corpus) for k in ("1", "2") if effs[k]["verdict"] == "не повторено"]
        und = [(k, corpus) for k in ("1", "2") if effs[k]["verdict"] == "невизначено"]
        if bad:
            stability = "не повторено: " + ", ".join(f"обертання {k} на {c}" for k, c in bad)
        elif not und and all(effs[k]["verdict"] == "повторено" for k in ("1", "2")):
            stability = "стійко до обертання"
        else:
            stability = "невизначено для обертання " + ",".join(str(k) for k, _ in und)
        out["corpora"][corpus] = dict(rotations={k: {kk: vv for kk, vv in v.items() if kk not in ("boot_mean", "boot_A", "boot_B")}
                                                    for k, v in effs.items()},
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
    schemes = [f"u{L}" for L in LEVELS]
    batch_schemes = D16.batch_schemes_for_rows(a.rows)
    rows = ["fp"] + schemes[:batch_schemes]      # exactly the same --rows total batch size as the measurement
    try:
        runner = BM.HFRunner(a.model_dir, device=a.device, dtype="legacy32", threads=a.threads or None, local_files_only=True, log=print)
        meter = BM.Meter(runner, 64)
        if str(a.device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            meter.window(seq, rows, BM.MainHook(rows, runner.device))
        peak = torch.cuda.max_memory_allocated() / 1e9 if str(a.device).startswith("cuda") else None
        res = dict(oom=False, window="wmt24pp_ell_5", tokens=len(seq), peak_gb=peak, device=a.device, rows=a.rows,
                   batch_rows=len(rows))
    except torch.cuda.OutOfMemoryError as e:
        res = dict(oom=True, window="wmt24pp_ell_5", tokens=len(seq), recommend="A100-40GB", error=str(e)[:200],
                   rows=a.rows)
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


def _meta(d, rot_pre=0, gpu="NVIDIA L4", eager=1e-5, torch_v="2.8", tf_v="4.57", ids_group=None):
    d = pathlib.Path(d); d.mkdir(parents=True, exist_ok=True)
    payload = dict(rot_pre=rot_pre, rot_seed=0, eager_max_abs_dlp=eager,
                   gpu_name=gpu, info=dict(gpus=[gpu], device="cuda", torch=torch_v, transformers=tf_v),
                   model_dir=str(d / "model"))
    if ids_group:
        payload["ids_group"] = ids_group
    (d / "meta.json").write_text(json.dumps(payload))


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
            _meta(d, ids_group="gemma2")
        res = verdict_a18(dirs, b=100, log=lambda *x: None)
        rec("a18_gates_pass", res["gates"]["passed"], res["gates"]["reasons"])
        rec("a18_summary_both_pretrained", res.get("summary_pre") == "на 9B спад є і проти pretrained бази",
            res.get("summary_pre"))
        rec("a18_all_podeshevshala", all(v == "подешевшала" for base in ("pretrained", "instruct")
            for c in ("ntrex", "wmt24pp") for k, v in res["corpora"][c]["results"].items()
            if k.startswith(base) and True for v in [v["verdict"]]))
        # corrupt gates: wrong GPU, tokens pretrained!=instruct, NLL, eager
        _meta(dirs["bggpt-9b"], gpu="NVIDIA A100", ids_group="gemma2")
        rb = verdict_a18(dirs, b=10, log=lambda *x: None)
        rec("a18_different_gpu_caught", not rb["gates"]["passed"] and "corpora" not in rb, rb["gates"]["reasons"][:1])
        _meta(dirs["bggpt-9b"], ids_group="gemma2")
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
        _meta(dirs["instruct"], eager=0.01, ids_group="gemma2")
        re_ = verdict_a18(dirs, b=10, log=lambda *x: None)
        rec("a18_eager_gate_caught", not re_["gates"]["passed"] and "corpora" not in re_, re_["gates"]["reasons"][:1])
        _meta(dirs["instruct"], ids_group="gemma2")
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
                _meta(d, rot_pre=int(k), gpu="NVIDIA L4", ids_group="mistral")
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
        _meta(base / "bielik-7b" / "rot1", rot_pre=1, ids_group="mistral")
        # rotation 2 with tiny/negative effect -> not repeated with rotation number
        _write_windows(base / "bielik-7b" / "rot2" / "windows.csv", prefix_scale={"pol": 1.5, "deu": 0.5})
        rn2 = verdict_rot(manifest, "7b", b=50, log=lambda *x: None)
        rec("a19_not_repeated_names_rotation", "не повторено" in rn2["stability"] and "2" in rn2["stability"], rn2["stability"])
        rec("a19_rot_pre_seed_in_meta", all(json.loads((pathlib.Path(v["dirs"][k]) / "meta.json").read_text())["rot_seed"] == 0
            for v in manifest["models"].values() for k in ("0", "1", "2")))
        # real bits_measure rotation matrices at ROT_PRE 0,1,2 are orthogonal and distinct
        import bits_measure as BM
        import torch
        mats = []
        old_pre = BM.ROT_PRE
        for rp in (0, 1, 2):
            BM.ROT_PRE, BM.ROT_SEED = rp, 0
            x = torch.randn(1, 2, 3, 32, generator=torch.Generator().manual_seed(1))
            R = BM.rotation(x)
            mats.append(R)
            rec(f"rot_pre_{rp}_orthogonal", float((R @ R.T - torch.eye(32)).abs().max()) < 1e-5)
        BM.ROT_PRE = old_pre
        rec("rot_pre_matrices_distinct", all(not torch.allclose(mats[i], mats[j]) for i in range(3) for j in range(i + 1, 3)))
        # real compact windows.csv + runs[*].eager_max_abs_dlp meta (bielik-7b in the repo)
        compact_dir = ROOT / "results/2026-12-22_support/data/bielik-7b.legacy32"
        if compact_dir.exists():
            wreal = D16.load_windows(compact_dir / "windows.csv", "ntrex")
            rec("real_compact_windows_load", "pol" in wreal and "u16" in wreal["pol"] and
                len(wreal["pol"]["u16"]["kl"]) == 32, list(wreal.get("pol", {}))[:5])
            rec("real_compact_variant_a_values", int(wreal["pol"]["fp"]["n"].sum()) == 14055 and
                abs(float(wreal["pol"]["u16"]["kl"].sum()) - 41.429) < 1e-3 and
                abs(float(wreal["eng"]["u16"]["kl"].sum()) - 54.3395) < 1e-3,
                (int(wreal["pol"]["fp"]["n"].sum()), float(wreal["pol"]["u16"]["kl"].sum()),
                 float(wreal["eng"]["u16"]["kl"].sum())))
            mreal = json.loads((compact_dir / "meta.json").read_text())
            eg = meta_eager(mreal, "ntrex", LANGS8)
            rec("real_meta_runs_eager_read", eg is not None and eg < 1e-3, eg)
            rec("real_meta_rot_from_args", meta_rot(mreal) == (0, 0), meta_rot(mreal))
            mreal_bad = json.loads(json.dumps(mreal))
            mreal_bad["runs"]["ntrex_eng"]["eager_max_abs_dlp"] = 0.01
            rec("real_meta_runs_eager_corrupt_caught", meta_eager(mreal_bad, "ntrex", LANGS8) >= 1e-3)
        # rows batching matches bits_measure.split_rows semantics (rows = schemes per batch, fp added separately)
        rec("d16_batch_schemes_for_rows5", D16.batch_schemes_for_rows(5) == 4 and D16.batch_schemes_for_rows(1) == 1
            and D16.batch_schemes_for_rows(2) == 1)
        rec("d16_scheme_batches_rows5_total", D16.scheme_batches_of(["u8","u11","u16","u23","u32","u64"], D16.batch_schemes_for_rows(5)) ==
            [["u8","u11","u16","u23"], ["u32","u64"]])
        rec("d16_scheme_batches_rows1", D16.scheme_batches_of(["u8","u16"], 1) == [["u8"], ["u16"]])
        # compact windows.csv has variant a and b: only variant a is used
        with tempfile.TemporaryDirectory() as td2:
            cp = pathlib.Path(td2) / "windows.csv"
            cp.write_text("corpus,variant,lang,partner,scheme,window,n,kl,dh,ek,ev,top1,nfp,nq\n"
                          "ntrex,a,pol,,fp,0,10,0,0,0,0,0,20,20\n"
                          "ntrex,a,pol,,u16,0,10,1,0,0,0,0,20,20\n"
                          "ntrex,b,pol,,fp,0,10,0,0,0,0,0,99,99\n"
                          "ntrex,b,pol,,u16,0,10,9,0,0,0,0,99,99\n")
            w2 = D16.load_windows(cp, "ntrex")
            rec("compact_variant_a_only", float(w2["pol"]["u16"]["kl"].sum()) == 1.0 and float(w2["pol"]["fp"]["lp"].sum()) == -20.0,
                (w2["pol"]["u16"]["kl"].tolist(), w2["pol"]["fp"]["lp"].tolist()))
        # raw bits_measure.py layout: one <corpus>_<lang>.csv per language, must keep fp and all uL
        with tempfile.TemporaryDirectory() as td3:
            rd = pathlib.Path(td3)
            lines = ["corpus,lang,scheme,window,n,kl_sum,lp_fp_sum,p2_sum"]
            for sch in ["fp"] + [f"u{L}" for L in LEVELS]:
                lines.append(f"ntrex,pol,{sch},0,100,{0 if sch=='fp' else 5},-200,30")
            (rd / "ntrex_pol.csv").write_text("\n".join(lines) + "\n")
            wr = load_measure_dir(rd, "ntrex")
            rec("raw_csv_keeps_fp", "pol" in wr and "fp" in wr["pol"] and "u16" in wr["pol"] and
                set(wr["pol"]).issuperset({"fp", "u16"}), sorted(wr.get("pol", {})))
        # A18 missing model must be a clean gate failure, not KeyError
        partial = {k: v for k, v in dirs.items() if k != "bggpt-9b"}
        rmiss = verdict_a18(partial, b=5, log=lambda *x: None)
        rec("a18_missing_model_clean_gate", not rmiss["gates"]["passed"] and "corpora" not in rmiss)
        # A19 missing language / different token counts / NVIDIA L40S must be caught
        d_rm = base / "bielik-7b" / "rot0" / "windows.csv"
        orig = d_rm.read_text()
        lines = orig.splitlines()
        kept = [lines[0]] + [l for l in lines[1:] if not l.startswith("ntrex,deu,")]
        d_rm.write_text("\n".join(kept) + "\n")
        rlang = verdict_rot(manifest, "7b", b=5, log=lambda *x: None)
        rec("a19_missing_language_caught", not rlang["gates"]["passed"] and "corpora" not in rlang,
            rlang["gates"]["reasons"][:1])
        d_rm.write_text(orig)
        _write_windows(base / "leolm-7b" / "rot2" / "windows.csv", prefix_scale={"pol": 0.95, "deu": 0.65}, tamper_lang="pol")
        rtok = verdict_rot(manifest, "7b", b=5, log=lambda *x: None)
        rec("a19_different_tokens_caught", not rtok["gates"]["passed"] and "corpora" not in rtok, rtok["gates"]["reasons"][:1])
        _write_windows(base / "leolm-7b" / "rot2" / "windows.csv", prefix_scale={"pol": 0.95, "deu": 0.65})
        for v in manifest["models"].values():
            _meta(v["dirs"]["1"], rot_pre=1, gpu="NVIDIA L40S", ids_group="mistral")
        rl40 = verdict_rot(manifest, "7b", b=5, log=lambda *x: None)
        rec("a19_l40s_rejected_for_7b", not rl40["gates"]["passed"] and "corpora" not in rl40, rl40["gates"]["reasons"][:1])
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
    m.add_argument("--ids-group"); m.add_argument("--rows", type=int, default=5)
    v = sub.add_parser("verdict")
    v.add_argument("--dirs", required=True, help="pretrained=DIR,instruct=DIR,mamaylm-9b=DIR,bggpt-9b=DIR")
    v.add_argument("--l40s-siblings", default=str(ROOT / "results/2026-12-22_support/cache_siblings.json"))
    v.add_argument("--l40s-instruct", help="optional JSON with L40S instruct-base verdicts")
    v.add_argument("--out", required=True); v.add_argument("--draws", type=int, default=10000)
    r = sub.add_parser("verdict-rot")
    r.add_argument("--manifest", required=True); r.add_argument("--pair", choices=("7b", "9b"), required=True)
    r.add_argument("--out", required=True); r.add_argument("--draws", type=int, default=10000)
    mp = sub.add_parser("memory-probe")
    mp.add_argument("--model-dir", required=True); mp.add_argument("--device", default="cuda"); mp.add_argument("--threads", type=int, default=0)
    mp.add_argument("--rows", type=int, default=5)
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest())
    elif a.cmd == "measure":
        measure_cmd(a)
    elif a.cmd == "verdict":
        dirs = dict(x.split("=", 1) for x in a.dirs.split(","))
        res = verdict_a18(dirs, a.l40s_siblings, l40s_instruct=a.l40s_instruct, b=a.draws, log=print)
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
