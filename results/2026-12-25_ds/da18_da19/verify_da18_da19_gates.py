#!/usr/bin/env python3
"""Blind gate verifier for D-A18 (second 9B base) and D-A19 (other rotations), PLAN@bfef2a27.

Usage:
  python3 verify_da18_da19_gates.py da18 --dirs pretrained=DIR,instruct=DIR,mamaylm-9b=DIR,bggpt-9b=DIR
  python3 verify_da18_da19_gates.py da19 --manifest MANIFEST.json
  python3 verify_da18_da19_gates.py selftest   (or --selftest)

D-A18 gates: exact four model dirs; eager <1e-3 on all 8 languages of NTREX and WMT24++; rotation
(rot_pre=0, rot_seed=0); ids_group gemma2; identical hardware on all four models and the card is A100
(PLAN@bfef2a27: D-A18 straight on A100); 32 windows / all levels u8..u64 / fp for all 8 languages; KL falls
with L; identical fp token counts across all four models (pretrained == instruct == adapted); WMT24++ NLL gate
(NLL pretrained English < instruct English; taught language lower in its model than in instruct and than in the
sibling). No KL/NLL numbers are printed.

D-A19 gates: manifest pair 7b or 9b; exact model/lang keys; for 7b the new rotations are 1 and 2 on exact
NVIDIA L4 (PLAN@bfef2a27; rotation 0 may be present as an extra but is not required, its version difference is
allowed); for 9b rotations 0,1,2 on A100 and the same card/session as D-A18; meta rotation (k, 0); eager <1e-3
on both corpora and eng + both taught languages; ids_group mistral (7b) / gemma2 (9b); exact hardware across
models/rotations (7b rot1/rot2 identical, exact NVIDIA L4; 9b all identical, A100); 32 windows and KL falling;
identical fp token counts across models and rotations. No KL numbers are printed.

Both load windows.csv / compact windows.csv (variant a only) / raw <corpus>_<lang>.csv layouts.
Prints PASS/FAIL per gate, REASONS, exit 0/1; synthetic selftest only, never opens real D-A18/D-A19 data.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import pathlib
import sys
import tempfile

LEVELS = (8, 11, 16, 23, 32, 64)
LANGS8 = ("eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell")
A18_MODELS = ("pretrained", "instruct", "mamaylm-9b", "bggpt-9b")
PAIR_AI = {"mamaylm-9b": "ukr", "bggpt-9b": "bul"}
PAIRS_ROT = {"7b": {"bielik-7b": "pol", "leolm-7b": "deu"},
             "9b": {"mamaylm-9b": "ukr", "bggpt-9b": "bul"}}
A18_GATES = ("dirs", "eager", "rotation", "ids_group", "hardware", "shape", "kl_falling", "tokens", "nll_gate")
A19_GATES = ("manifest", "rotations", "eager", "ids_group", "hardware", "shape", "kl_falling", "tokens")


def load_windows(path: pathlib.Path, corpus: str | None = None) -> dict:
    """Return {corpus: {lang: {scheme: {window: (n, kl, lp)}}}}; variant != a is ignored."""
    rows: dict = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("variant") and r["variant"] != "a":
                continue
            c = r.get("corpus") or corpus
            if c is None or (corpus is not None and c != corpus):
                continue
            lang, sch = r["lang"], r["scheme"]
            try:
                w = int(r["window"])
                n = int(r["n"])
                kl = float(r["kl"]) if "kl" in r and r.get("kl", "") != "" else float(r["kl_sum"])
                if "lp_fp_sum" in r and r.get("lp_fp_sum", "") != "":
                    lp = float(r["lp_fp_sum"])
                elif "nfp" in r and r.get("nfp", "") != "":
                    lp = -float(r["nfp"])
                else:
                    lp = 0.0
            except Exception:
                continue
            rows.setdefault(c, {}).setdefault(lang, {}).setdefault(sch, {})[w] = (n, kl, lp)
    return rows


def load_measure_dir(d: pathlib.Path, corpus: str) -> dict:
    if (d / "windows.csv").exists():
        w = load_windows(d / "windows.csv", corpus)
        return w.get(corpus, {})
    files = sorted(d.glob(f"{corpus}_*.csv"))
    if not files:
        raise FileNotFoundError(f"no windows.csv or {corpus}_*.csv in {d}")
    out: dict = {}
    for f in files:
        part = load_windows(f, corpus).get(corpus, {})
        for lang, bys in part.items():
            out.setdefault(lang, {})
            for sch, byw in bys.items():
                out[lang].setdefault(sch, {}).update(byw)
    if not out:
        raise FileNotFoundError(f"no {corpus} rows in {d}")
    return out


def meta_rot(m: dict):
    args = m.get("args") if isinstance(m.get("args"), dict) else {}
    rp = m.get("rot_pre", args.get("rot_pre"))
    rs = m.get("rot_seed", args.get("rot_seed"))
    if rp is None or rs is None:
        return None
    try:
        return int(rp), int(rs)
    except Exception:
        return None


def meta_hw(m: dict):
    info = m.get("info", {}) if isinstance(m.get("info"), dict) else {}
    gpus = info.get("gpus")
    gpu = tuple(gpus) if gpus else ((info.get("device"),) if info.get("device") else ())
    gpu_name = m.get("gpu_name") if isinstance(m, dict) else None
    if not gpu and gpu_name:
        gpu = (gpu_name,)
    if not gpu_name and len(gpu) == 1:
        gpu_name = gpu[0]
    return gpu, gpu_name, info.get("torch"), info.get("transformers")


def eager_value(m: dict, corpus: str, langs) -> float | None:
    if "eager_max_abs_dlp" in m:
        try:
            return float(m["eager_max_abs_dlp"])
        except Exception:
            return None
    runs = m.get("runs")
    if isinstance(runs, dict) and runs:
        keys = [f"{corpus}_{l}" for l in langs]
        vals = []
        for k in keys:
            r = runs.get(k)
            if not isinstance(r, dict) or r.get("eager_max_abs_dlp") is None:
                return None
            try:
                vals.append(float(r["eager_max_abs_dlp"]))
            except Exception:
                return None
        if vals:
            return max(vals)
    return None


def is_a100(gpu) -> bool:
    return len(gpu) == 1 and "A100" in str(gpu[0]).upper()


def is_exact_l4(gpu) -> bool:
    return len(gpu) == 1 and str(gpu[0]).strip() == "NVIDIA L4"


def _print(out, gates, reasons: dict) -> None:
    failed = False
    for g in gates:
        st = "FAIL" if reasons[g] else "PASS"
        if st == "FAIL":
            failed = True
        print(f"{st} {g}", file=out)
    if failed:
        print("REASONS:", file=out)
        for g in gates:
            for r in reasons[g]:
                print(f"- {g}: {r}", file=out)
    print(f"RESULT: {'FAIL' if failed else 'PASS'}", file=out)


def _check_shape(w: dict, langs, gates_reasons: dict, label: str, corpus: str):
    for lang in langs:
        ww = w.get(lang)
        if not isinstance(ww, dict) or "fp" not in ww:
            gates_reasons["shape"].append(f"{label}/{corpus}/{lang}: missing fp/language")
            continue
        if not all(f"u{L}" in ww for L in LEVELS):
            gates_reasons["shape"].append(f"{label}/{corpus}/{lang}: missing scheme")
            continue
        for sch in ("fp", *(f"u{L}" for L in LEVELS)):
            if sorted(ww[sch]) != list(range(32)):
                gates_reasons["shape"].append(f"{label}/{corpus}/{lang}: scheme is not 32 windows")
                break


def _check_kl(w: dict, langs, reasons: dict, label: str, corpus: str):
    for lang in langs:
        ww = w.get(lang, {})
        if not all(f"u{L}" in ww for L in LEVELS):
            continue
        sums = []
        ok = True
        for L in LEVELS:
            vals = [v[1] for v in ww[f"u{L}"].values()]
            if not vals:
                ok = False
                break
            s = sum(vals)
            if not math.isfinite(s):
                ok = False
                break
            sums.append(s)
        if not ok:
            reasons["kl_falling"].append(f"{label}/{corpus}/{lang}: non-finite/missing KL")
        elif not all(sums[i + 1] < sums[i] for i in range(len(sums) - 1)):
            reasons["kl_falling"].append(f"{label}/{corpus}/{lang}: KL not falling with L")


def _nll_rows(w: dict, lang: str) -> float:
    fp = w[lang]["fp"]
    n = sum(v[0] for v in fp.values())
    lp = sum(v[2] for v in fp.values())
    if n <= 0:
        raise ValueError("non-positive token count")
    return -lp / n


# ---------------------------------------------------------------- D-A18
def verify_da18(dirs: dict[str, str], out=None) -> int:
    out = out if out is not None else sys.stdout
    reasons: dict[str, list[str]] = {g: [] for g in A18_GATES}
    if set(dirs) != set(A18_MODELS):
        reasons["dirs"].append("expected exact dirs pretrained,instruct,mamaylm-9b,bggpt-9b")
        for g in A18_GATES[1:]:
            reasons[g].append("not evaluated: model dirs invalid")
        _print(out, A18_GATES, reasons)
        return 1

    metas, loaded = {}, {}
    for m in A18_MODELS:
        d = pathlib.Path(dirs[m])
        try:
            meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
            metas[m] = meta
        except Exception:
            for g in ("eager", "rotation", "ids_group", "hardware"):
                reasons[g].append(f"{m}: cannot read meta.json")
            meta = None
        for corpus in ("ntrex", "wmt24pp"):
            try:
                if (d / "windows.csv").exists() or list(d.glob(f"{corpus}_*.csv")):
                    loaded[m, corpus] = load_measure_dir(d, corpus)
                else:
                    loaded[m, corpus] = {}
            except Exception:
                loaded[m, corpus] = {}
                for g in ("shape", "kl_falling", "tokens"):
                    reasons[g].append(f"{m}/{corpus}: cannot load windows")
                if corpus == "wmt24pp":
                    reasons["nll_gate"].append(f"{m}/{corpus}: cannot load windows")
        if meta is not None:
            for corpus in ("ntrex", "wmt24pp"):
                ev = eager_value(meta, corpus, LANGS8)
                if ev is None:
                    reasons["eager"].append(f"{m}/{corpus}: eager gate missing")
                elif not math.isfinite(ev) or ev < 0 or ev >= 1e-3:
                    reasons["eager"].append(f"{m}/{corpus}: eager gate failed")
            if meta_rot(meta) != (0, 0):
                reasons["rotation"].append(f"{m}: rotation meta is not (0,0)")
            if meta.get("ids_group") != "gemma2":
                reasons["ids_group"].append(f"{m}: ids_group is not gemma2")

    # hardware: complete, identical, A100 single card
    hws = {m: meta_hw(meta) for m, meta in metas.items()}
    if len(hws) == len(A18_MODELS):
        for m, h in hws.items():
            if not h[0] or h[2] is None or h[3] is None or not h[1]:
                reasons["hardware"].append(f"{m}: incomplete hardware meta")
            elif not is_a100(h[0]):
                reasons["hardware"].append(f"{m}: D-A18 must be measured on A100 (PLAN@bfef2a27)")
        if len(set(hws.values())) > 1:
            reasons["hardware"].append("different GPU/torch/transformers across the four models")

    # shape + KL
    for m in A18_MODELS:
        for corpus in ("ntrex", "wmt24pp"):
            w = loaded.get((m, corpus), {})
            _check_shape(w, LANGS8, reasons, m, corpus)
            _check_kl(w, LANGS8, reasons, m, corpus)

    # tokens: pretrained is the reference
    for corpus in ("ntrex", "wmt24pp"):
        ref = loaded.get(("pretrained", corpus), {})
        for m in A18_MODELS:
            w = loaded.get((m, corpus), {})
            for lang in LANGS8:
                if lang not in ref or lang not in w or "fp" not in ref[lang] or "fp" not in w[lang]:
                    reasons["tokens"].append(f"{m}/{corpus}/{lang}: missing fp tokens")
                    continue
                rn = [v[0] for _, v in sorted(ref[lang]["fp"].items())]
                wn = [v[0] for _, v in sorted(w[lang]["fp"].items())]
                if rn != wn:
                    reasons["tokens"].append(f"tokens differ {m} vs pretrained {corpus}/{lang}")

    # NLL gate on WMT24++ (never prints values)
    needed = {m: loaded.get((m, "wmt24pp"), {}) for m in A18_MODELS}
    if all(m in needed and all(l in needed[m] and "fp" in needed[m].get(l, {}) for l in ("eng", "ukr", "bul"))
           for m in A18_MODELS):
        try:
            def nll(m, l):
                return _nll_rows(needed[m], l)
            if not nll("pretrained", "eng") < nll("instruct", "eng"):
                reasons["nll_gate"].append("pretrained English NLL is not lower than instruct")
            for m, taught in PAIR_AI.items():
                sib = "bggpt-9b" if m == "mamaylm-9b" else "mamaylm-9b"
                if not nll(m, taught) < nll("instruct", taught):
                    reasons["nll_gate"].append(f"{m}/{taught}: NLL not lower than instruct")
                if not nll(m, taught) < nll(sib, taught):
                    reasons["nll_gate"].append(f"{m}/{taught}: NLL not lower than sibling")
        except Exception:
            reasons["nll_gate"].append("cannot evaluate NLL gate")
    else:
        reasons["nll_gate"].append("missing WMT24++ data for NLL gate")

    _print(out, A18_GATES, reasons)
    return 1 if any(reasons[g] for g in A18_GATES) else 0


# ---------------------------------------------------------------- D-A19
def verify_da19(manifest_path: str, out=None, pair_override: str | None = None) -> int:
    out = out if out is not None else sys.stdout
    reasons: dict[str, list[str]] = {g: [] for g in A19_GATES}
    try:
        manifest = json.loads(pathlib.Path(manifest_path).read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("manifest is not an object")
    except Exception:
        reasons["manifest"].append("cannot read manifest json")
        for g in A19_GATES[1:]:
            reasons[g].append("not evaluated: manifest unreadable")
        _print(out, A19_GATES, reasons)
        return 1

    pair = pair_override or manifest.get("pair")
    if pair not in PAIRS_ROT:
        reasons["manifest"].append("pair must be 7b or 9b")
        for g in A19_GATES[1:]:
            reasons[g].append("not evaluated: invalid pair")
        _print(out, A19_GATES, reasons)
        return 1
    if "pair" in manifest and manifest.get("pair") != pair:
        reasons["manifest"].append("manifest pair differs from --pair")
    spec = PAIRS_ROT[pair]
    models_map = manifest.get("models")
    if not isinstance(models_map, dict) or set(models_map) != set(spec):
        reasons["manifest"].append(f"manifest models must be exactly {sorted(spec)}")
        for g in ("rotations", "eager", "ids_group", "hardware", "shape", "kl_falling", "tokens"):
            reasons[g].append("not evaluated: manifest models invalid")
        _print(out, A19_GATES, reasons)
        return 1

    required_rots = {"1", "2"} if pair == "7b" else {"0", "1", "2"}
    allowed_rots = {"0", "1", "2"} if pair == "7b" else {"0", "1", "2"}
    for model in spec:
        info = models_map.get(model)
        if not isinstance(info, dict):
            reasons["manifest"].append(f"{model}: model entry is not an object")
            continue
        if info.get("lang") != spec[model]:
            reasons["manifest"].append(f"{model}: manifest lang differs from expected")
        dirs_m = info.get("dirs")
        if not isinstance(dirs_m, dict):
            reasons["rotations"].append(f"{model}: dirs missing")
            continue
        keys = set(dirs_m)
        if not required_rots <= keys:
            reasons["rotations"].append(f"{model}: missing required rotation(s) {sorted(required_rots - keys)}")
        if not keys <= allowed_rots:
            reasons["rotations"].append(f"{model}: unexpected rotation keys {sorted(keys - allowed_rots)}")

    # load metas/data for present required (and optional rot0 on 7b)
    metas, loaded = {}, {}
    ids_expected = "mistral" if pair == "7b" else "gemma2"
    for model in spec:
        info = models_map.get(model, {})
        dirs_m = info.get("dirs", {}) if isinstance(info, dict) else {}
        if not isinstance(dirs_m, dict):
            continue
        for k in sorted(set(dirs_m) & allowed_rots, key=int):
            d = pathlib.Path(dirs_m[k])
            try:
                meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
                metas[model, k] = meta
            except Exception:
                for g in ("rotations", "eager", "ids_group"):
                    reasons[g].append(f"{model}/{k}: cannot read meta.json")
                meta = None
            for corpus in ("ntrex", "wmt24pp"):
                try:
                    loaded[model, k, corpus] = load_measure_dir(d, corpus) if (
                        (d / "windows.csv").exists() or list(d.glob(f"{corpus}_*.csv"))) else {}
                except Exception:
                    loaded[model, k, corpus] = {}
                    for g in ("shape", "kl_falling", "tokens"):
                        reasons[g].append(f"{model}/{k}/{corpus}: cannot load windows")
            if meta is None:
                continue
            mr = meta_rot(meta)
            if k == "0":
                if mr != (0, 0):
                    reasons["rotations"].append(f"{model}/{k}: rotation meta is not (0,0)")
            elif mr != (int(k), 0):
                reasons["rotations"].append(f"{model}/{k}: rotation meta is not ({k},0)")
            if meta.get("ids_group") != ids_expected:
                reasons["ids_group"].append(f"{model}/{k}: ids_group is not {ids_expected}")
            other_lang = spec[[mm for mm in spec if mm != model][0]]
            for corpus in ("ntrex", "wmt24pp"):
                ev = eager_value(meta, corpus, ("eng", spec[model], other_lang))
                if ev is None:
                    reasons["eager"].append(f"{model}/{k}/{corpus}: eager gate missing")
                elif not math.isfinite(ev) or ev < 0 or ev >= 1e-3:
                    reasons["eager"].append(f"{model}/{k}/{corpus}: eager gate failed")

    # shape + KL for eng + both taught languages
    taught_langs = ("eng", spec[list(spec)[0]], spec[list(spec)[1]])
    for (model, k), _meta in metas.items():
        for corpus in ("ntrex", "wmt24pp"):
            w = loaded.get((model, k, corpus), {})
            _check_shape(w, taught_langs, reasons, f"{model}/{k}", corpus)
            _check_kl(w, taught_langs, reasons, f"{model}/{k}", corpus)

    # hardware
    hws = {key: meta_hw(meta) for key, meta in metas.items()}
    for key, h in hws.items():
        if not h[0] or h[2] is None or h[3] is None or not h[1]:
            reasons["hardware"].append(f"{key[0]}/{key[1]}: incomplete hardware meta")
    if pair == "7b":
        for key, h in hws.items():
            if h[0] and not is_exact_l4(h[0]):
                reasons["hardware"].append(f"{key[0]}/{key[1]}: D-A19 7B requires exact NVIDIA L4 (PLAN@bfef2a27)")
        k12 = {key: h for key, h in hws.items() if key[1] in ("1", "2")}
        if len(k12) > 1 and len(set(k12.values())) > 1:
            reasons["hardware"].append("rot1/rot2 must share GPU/torch/transformers across models")
    else:
        for key, h in hws.items():
            if h[0] and not is_a100(h[0]):
                reasons["hardware"].append(f"{key[0]}/{key[1]}: D-A19 9B must be on A100 (same card/session as D-A18)")
        if len(hws) > 1 and len(set(hws.values())) > 1:
            reasons["hardware"].append("9B rotations must share exact GPU/torch/transformers")

    # tokens across models and rotations
    first_model = list(spec)[0]
    first_k = "1" if pair == "7b" else "0"
    for corpus in ("ntrex", "wmt24pp"):
        ref = loaded.get((first_model, first_k, corpus), {})
        for model in spec:
            info = models_map.get(model, {})
            dirs_m = info.get("dirs", {}) if isinstance(info, dict) else {}
            if not isinstance(dirs_m, dict):
                continue
            for k in sorted(set(dirs_m) & allowed_rots, key=int):
                w = loaded.get((model, k, corpus), {})
                for lang in taught_langs:
                    if lang not in ref or lang not in w or "fp" not in ref[lang] or "fp" not in w[lang]:
                        reasons["tokens"].append(f"{model}/{k}/{corpus}/{lang}: missing fp tokens")
                        continue
                    rn = [v[0] for _, v in sorted(ref[lang]["fp"].items())]
                    wn = [v[0] for _, v in sorted(w[lang]["fp"].items())]
                    if rn != wn:
                        reasons["tokens"].append(f"tokens differ {model}/{k} {corpus}/{lang}")

    _print(out, A19_GATES, reasons)
    return 1 if any(reasons[g] for g in A19_GATES) else 0


# ---------------------------------------------------------------- synthetic selftest
def _write_full(path: pathlib.Path, *, nll=None, token_shift=None, kl_break=None, scale=None):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nll = nll or {}
    token_shift = token_shift or {}
    kl_break = kl_break or set()
    scale = scale or 0.0
    with open(path, "w", encoding="utf-8") as f:
        f.write("corpus,lang,scheme,window,n,kl_sum,lp_fp_sum,p2_sum\n")
        for corpus in ("ntrex", "wmt24pp"):
            for lang in LANGS8:
                for wi in range(32):
                    nn = 200 + (wi % 3) + token_shift.get((corpus, lang), 0)
                    lp = -2.0 * nll.get((corpus, lang), 2.0) * nn
                    f.write(f"{corpus},{lang},fp,{wi},{nn},0,{lp:.6f},{0.3*nn:.6f}\n")
                    for L in LEVELS:
                        k = math.exp(-2.0 * (math.log2(L) - 4.0)) * 2.0 ** (2.0 * scale)
                        sentinel = 987654.321 if (corpus, lang, L) in kl_break else 0.0
                        f.write(f"{corpus},{lang},u{L},{wi},{nn},{k*nn + sentinel:.6f},{lp:.6f},{0.3*nn:.6f}\n")


def _write_compact(path: pathlib.Path, *, nll=None, token_shift=None, kl_break=None):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nll = nll or {}
    token_shift = token_shift or {}
    kl_break = kl_break or set()
    with open(path, "w", encoding="utf-8") as f:
        f.write("corpus,variant,lang,partner,scheme,window,n,kl,dh,ek,ev,top1,nfp,nq\n")
        for corpus in ("ntrex", "wmt24pp"):
            for lang in LANGS8:
                for wi in range(32):
                    nn = 200 + (wi % 3) + token_shift.get((corpus, lang), 0)
                    nfp = 2.0 * nll.get((corpus, lang), 2.0) * nn
                    f.write(f"{corpus},a,{lang},,fp,{wi},{nn},0,0,0,0,0,{nfp:.6f},1\n")
                    for L in LEVELS:
                        k = math.exp(-2.0 * (math.log2(L) - 4.0))
                        sentinel = 987654.321 if (corpus, lang, L) in kl_break else 0.0
                        f.write(f"{corpus},a,{lang},,u{L},{wi},{nn},{k*nn + sentinel:.6f},0,0,0,0,{nfp:.6f},1\n")
                    # variant b must be ignored by the loader
                    f.write(f"{corpus},b,{lang},,u16,{wi},{nn},999999.0,0,0,0,0,{nfp:.6f},1\n")


def _write_raw_dir(d: pathlib.Path, *, corpus="ntrex", nll=None, token_shift=None, kl_break=None):
    d = pathlib.Path(d)
    d.mkdir(parents=True, exist_ok=True)
    nll = nll or {}
    token_shift = token_shift or {}
    kl_break = kl_break or set()
    for lang in LANGS8:
        with open(d / f"{corpus}_{lang}.csv", "w", encoding="utf-8") as f:
            f.write("corpus,lang,scheme,window,n,kl_sum,lp_fp_sum,p2_sum\n")
            for wi in range(32):
                nn = 200 + (wi % 3) + token_shift.get((corpus, lang), 0)
                lp = -2.0 * nll.get((corpus, lang), 2.0) * nn
                f.write(f"{corpus},{lang},fp,{wi},{nn},0,{lp:.6f},{0.3*nn:.6f}\n")
                for L in LEVELS:
                    k = math.exp(-2.0 * (math.log2(L) - 4.0))
                    sentinel = 987654.321 if (corpus, lang, L) in kl_break else 0.0
                    f.write(f"{corpus},{lang},u{L},{wi},{nn},{k*nn + sentinel:.6f},{lp:.6f},{0.3*nn:.6f}\n")


def _meta(md: pathlib.Path, *, rot_pre=0, eager=1e-5, ids_group="gemma2", gpu=("NVIDIA A100-SXM4-40GB",),
          torch_v="2.8", tf_v="5.14.1", runs_eager=False):
    md.mkdir(parents=True, exist_ok=True)
    payload = dict(rot_pre=rot_pre, rot_seed=0, ids_group=ids_group, gpu_name=gpu[0],
                   info=dict(gpus=list(gpu), device="cuda", torch=torch_v, transformers=tf_v))
    if runs_eager:
        payload["runs"] = {f"{c}_{l}": dict(eager_max_abs_dlp=eager) for c in ("ntrex", "wmt24pp") for l in LANGS8}
    else:
        payload["eager_max_abs_dlp"] = eager
    (md / "meta.json").write_text(json.dumps(payload))


def selftest() -> int:
    checks = []

    def rec(name, cond, info=""):
        checks.append((name, bool(cond), info))
        print(f"selftest {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)

    def run18(dirs):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = verify_da18(dirs, out=buf)
        return rc, buf.getvalue()

    def run19(path, pair=None):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = verify_da19(path, out=buf, pair_override=pair)
        return rc, buf.getvalue()

    with tempfile.TemporaryDirectory(prefix="da18_19_gates_") as td0:
        td = pathlib.Path(td0)

        # ---------- D-A18 full layout synthetic pass
        d18 = {m: td / "a18" / m for m in A18_MODELS}
        nll = {("wmt24pp", "eng"): 2.0, ("wmt24pp", "ukr"): 2.0, ("wmt24pp", "bul"): 2.0}
        def write18(mode="full", **kw):
            for m in A18_MODELS:
                nf = dict(nll)
                if m == "pretrained":
                    nf[("wmt24pp", "eng")] = 1.6
                if m == "mamaylm-9b":
                    nf[("wmt24pp", "ukr")] = 1.6
                if m == "bggpt-9b":
                    nf[("wmt24pp", "bul")] = 1.6
                for k, v in kw.get("nll_override", {}).get(m, {}).items():
                    nf[k] = v
                ts = kw.get("token_shift", {}).get(m, {})
                kb = set(kw.get("kl_break", {}).get(m, []))
                if mode == "full":
                    _write_full(d16 := d18[m] / "windows.csv", nll=nf, token_shift=ts, kl_break=kb)
                elif mode == "compact":
                    _write_compact(d18[m] / "windows.csv", nll=nf, token_shift=ts, kl_break=kb)
                elif mode == "raw":
                    for c in ("ntrex", "wmt24pp"):
                        _write_raw_dir(d18[m], corpus=c, nll=nf, token_shift=ts, kl_break=kb)
                _meta(d18[m], ids_group=kw.get("ids_group", {}).get(m, "gemma2"),
                      gpu=kw.get("gpu", {}).get(m, ("NVIDIA A100-SXM4-40GB",)),
                      eager=kw.get("eager", {}).get(m, 1e-5),
                      rot_pre=kw.get("rot_pre", {}).get(m, 0),
                      runs_eager=kw.get("runs_eager", False))
        write18()
        rc, out = run18({m: str(d18[m]) for m in A18_MODELS})
        rec("a18_full_pass", rc == 0 and "RESULT: PASS" in out and all(f"PASS {g}" in out for g in A18_GATES))
        rec("a18_no_metric_numbers_printed", "987654" not in out and "ratio" not in out.lower() and "did" not in out.lower())

        # compact windows.csv (variant a only) pass
        write18("compact")
        rc, out = run18({m: str(d18[m]) for m in A18_MODELS})
        rec("a18_compact_pass", rc == 0 and "RESULT: PASS" in out)
        # raw <corpus>_<lang>.csv layout pass
        for m in A18_MODELS:
            for f in (d18[m]).glob("*"):
                if f.is_file():
                    f.unlink()
        write18("raw")
        rc, out = run18({m: str(d18[m]) for m in A18_MODELS})
        rec("a18_raw_layout_pass", rc == 0 and "RESULT: PASS" in out)

        # corruptions on full layout
        for m in A18_MODELS:
            for f in (d18[m]).glob("*"):
                if f.is_file():
                    f.unlink()
        write18()
        rc, out = run18({m: str(d18[m]) for m in A18_MODELS[:-1]})
        rec("a18_missing_model_caught", rc == 1 and "FAIL dirs" in out)

        write18(gpu={"bggpt-9b": ("NVIDIA L4",)})
        rc, out = run18({m: str(d18[m]) for m in A18_MODELS})
        rec("a18_l4_rejected", rc == 1 and "FAIL hardware" in out)

        write18(eager={"instruct": 0.01})
        rc, out = run18({m: str(d18[m]) for m in A18_MODELS})
        rec("a18_eager_caught", rc == 1 and "FAIL eager" in out)

        write18(rot_pre={"mamaylm-9b": 1})
        rc, out = run18({m: str(d18[m]) for m in A18_MODELS})
        rec("a18_rotation_caught", rc == 1 and "FAIL rotation" in out)

        write18(ids_group={"bggpt-9b": "mistral"})
        rc, out = run18({m: str(d18[m]) for m in A18_MODELS})
        rec("a18_ids_group_caught", rc == 1 and "FAIL ids_group" in out)

        write18(nll_override={"pretrained": {("wmt24pp", "eng"): 2.5}})
        rc, out = run18({m: str(d18[m]) for m in A18_MODELS})
        rec("a18_nll_eng_caught", rc == 1 and "FAIL nll_gate" in out)

        write18(nll_override={"mamaylm-9b": {("wmt24pp", "ukr"): 2.5}})
        rc, out = run18({m: str(d18[m]) for m in A18_MODELS})
        rec("a18_nll_taught_caught", rc == 1 and "FAIL nll_gate" in out)

        write18(token_shift={"instruct": {("ntrex", "eng"): 1}})
        rc, out = run18({m: str(d18[m]) for m in A18_MODELS})
        rec("a18_tokens_caught", rc == 1 and "FAIL tokens" in out)

        write18(kl_break={"mamaylm-9b": [("ntrex", "ukr", 64)]})
        rc, out = run18({m: str(d18[m]) for m in A18_MODELS})
        rec("a18_kl_falling_caught", rc == 1 and "FAIL kl_falling" in out and "987654" not in out)

        # runs[*].eager_max_abs_dlp format accepted
        for m in A18_MODELS:
            (d18[m] / "windows.csv").unlink()
        write18(runs_eager=True)
        rc, out = run18({m: str(d18[m]) for m in A18_MODELS})
        rec("a18_runs_eager_format_pass", rc == 0 and "RESULT: PASS" in out)
        # missing language
        p = d18["bggpt-9b"] / "windows.csv"
        lines = p.read_text().splitlines()
        p.write_text("\n".join([lines[0]] + [l for l in lines[1:] if not l.startswith("ntrex,deu,")]) + "\n")
        rc, out = run18({m: str(d18[m]) for m in A18_MODELS})
        rec("a18_missing_language_caught", rc == 1 and "FAIL shape" in out)

        # ---------- D-A19 7b rotations 1,2 only on exact NVIDIA L4
        def write19(pair, rots, *, gpu="NVIDIA L4", rot_override=None, token_shift=None, kl_break=None,
                    eager=None, ids_group=None, lang_override=None, extra_rot0=False):
            spec = PAIRS_ROT[pair]
            manifest = {"pair": pair, "models": {}}
            for mdl, taught in spec.items():
                dirs_m = {}
                for k in rots:
                    d = td / "a19" / pair / mdl / f"rot{k}"
                    dirs_m[str(k)] = str(d)
                    _write_full(d / "windows.csv", nll={}, token_shift=(token_shift or {}).get((mdl, int(k)), {}),
                                kl_break=set((kl_break or {}).get((mdl, int(k)), [])))
                    _meta(d, rot_pre=(rot_override or {}).get((mdl, int(k)), int(k)),
                          gpu=(gpu,), eager=(eager or {}).get((mdl, int(k)), 1e-5),
                          ids_group=(ids_group or {}).get(mdl, "mistral" if pair == "7b" else "gemma2"))
                manifest["models"][mdl] = dict(lang=(lang_override or {}).get(mdl, taught), dirs=dirs_m)
            mp = td / f"manifest_{pair}.json"
            mp.write_text(json.dumps(manifest))
            return str(mp)

        m7 = write19("7b", ["1", "2"])
        rc, out = run19(m7)
        rec("a19_7b_rot12_l4_pass", rc == 0 and "RESULT: PASS" in out and all(f"PASS {g}" in out for g in A19_GATES))
        rec("a19_no_metric_numbers_printed", "987654" not in out and "ratio" not in out.lower()
            and "did" not in out.lower())

        m7_012 = write19("7b", ["0", "1", "2"])
        rc, out = run19(m7_012)
        rec("a19_7b_rot0_optional_pass", rc == 0 and "RESULT: PASS" in out)

        m7 = write19("7b", ["1", "2"], gpu="NVIDIA L40S")
        rc, out = run19(m7)
        rec("a19_7b_l40s_rejected", rc == 1 and "FAIL hardware" in out)

        m7 = write19("7b", ["1", "2"], gpu="NVIDIA A100-SXM4-40GB")
        rc, out = run19(m7)
        rec("a19_7b_a100_rejected", rc == 1 and "FAIL hardware" in out)

        m7 = write19("7b", ["1", "2"])
        mp = pathlib.Path(m7); man = json.loads(mp.read_text()); del man["models"]["leolm-7b"]["dirs"]["2"]
        mp.write_text(json.dumps(man))
        rc, out = run19(m7)
        rec("a19_7b_missing_rot2_caught", rc == 1 and "FAIL rotations" in out)

        m7 = write19("7b", ["1", "2"], rot_override={("bielik-7b", 1): 0})
        rc, out = run19(m7)
        rec("a19_wrong_rot_pre_caught", rc == 1 and "FAIL rotations" in out)

        m7 = write19("7b", ["1", "2"], eager={("leolm-7b", 2): 0.01})
        rc, out = run19(m7)
        rec("a19_eager_caught", rc == 1 and "FAIL eager" in out)

        m7 = write19("7b", ["1", "2"], ids_group={"bielik-7b": "gemma2"})
        rc, out = run19(m7)
        rec("a19_ids_group_caught", rc == 1 and "FAIL ids_group" in out)

        m7 = write19("7b", ["1", "2"], lang_override={"leolm-7b": "pol"})
        rc, out = run19(m7)
        rec("a19_manifest_lang_caught", rc == 1 and "FAIL manifest" in out)

        m7 = write19("7b", ["1", "2"], token_shift={("bielik-7b", 1): {("ntrex", "eng"): 1}})
        rc, out = run19(m7)
        rec("a19_tokens_caught", rc == 1 and "FAIL tokens" in out)

        m7 = write19("7b", ["1", "2"], kl_break={("leolm-7b", 2): [("ntrex", "deu", 64)]})
        rc, out = run19(m7)
        rec("a19_kl_falling_caught", rc == 1 and "FAIL kl_falling" in out and "987654" not in out)

        # 9b rotations 0,1,2 on A100
        m9 = write19("9b", ["0", "1", "2"], gpu="NVIDIA A100-SXM4-40GB")
        rc, out = run19(m9)
        rec("a19_9b_rot012_a100_pass", rc == 0 and "RESULT: PASS" in out)

        m9 = write19("9b", ["0", "1", "2"], gpu="NVIDIA L4")
        rc, out = run19(m9)
        rec("a19_9b_l4_rejected", rc == 1 and "FAIL hardware" in out)

        m9 = write19("9b", ["0", "1"], gpu="NVIDIA A100-SXM4-40GB")
        rc, out = run19(m9)
        rec("a19_9b_missing_rot_caught", rc == 1 and "FAIL rotations" in out)

        # 9b hardware difference across rotations
        m9 = write19("9b", ["0", "1", "2"], gpu="NVIDIA A100-SXM4-40GB")
        p = td / "a19" / "9b" / "mamaylm-9b" / "rot2" / "meta.json"
        mm = json.loads(p.read_text()); mm["info"]["torch"] = "9.9"; p.write_text(json.dumps(mm))
        rc, out = run19(m9)
        rec("a19_9b_hw_mismatch_caught", rc == 1 and "FAIL hardware" in out)

        # 7b rot1/rot2 hardware mismatch
        m7 = write19("7b", ["1", "2"])
        p = td / "a19" / "7b" / "bielik-7b" / "rot2" / "meta.json"
        mm = json.loads(p.read_text()); mm["info"]["transformers"] = "9.9"; p.write_text(json.dumps(mm))
        rc, out = run19(m7)
        rec("a19_7b_hw_mismatch_caught", rc == 1 and "FAIL hardware" in out)

    ok = all(c[1] for c in checks)
    print(f"selftest RESULT: {'PASS' if ok else 'FAIL'} ({sum(c[1] for c in checks)}/{len(checks)} checks)")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("selftest")
    a18 = sub.add_parser("da18")
    a18.add_argument("--dirs", required=True, help="pretrained=DIR,instruct=DIR,mamaylm-9b=DIR,bggpt-9b=DIR")
    a19 = sub.add_parser("da19")
    a19.add_argument("--manifest", required=True)
    a19.add_argument("--pair", choices=("7b", "9b"))
    a = ap.parse_args()
    if a.selftest or a.cmd == "selftest":
        return selftest()
    if a.cmd == "da18":
        dirs = {}
        for part in a.dirs.split(","):
            if "=" not in part:
                ap.error("--dirs must be NAME=DIR pairs separated by commas")
            k, v = part.split("=", 1)
            dirs[k.strip()] = v.strip()
        return verify_da18(dirs)
    if a.cmd == "da19":
        return verify_da19(a.manifest, pair_override=a.pair)
    ap.error("choose da18, da19 or selftest")
    return 2


if __name__ == "__main__":
    sys.exit(main())
