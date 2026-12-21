#!/usr/bin/env python3
"""E13 survey table (results/2026-12-20_e13/PLAN.md section 6 + A1 n_ctx column).

Reads the committed score files of the E13 survey branch, the V1/V2-lite evidence, the HF reference (tenzo.kv HFRunner)
and the registry/ids metadata; writes table_e13_survey.csv with pooled NLL sums and 95% paired-bootstrap intervals
(10 000 resamples, seed 0; the same window-index set for every cell, as T54 B-A6 / Colab E13-L).

    python scripts/e13_survey_table.py [--run results/2026-12-20_e13/survey]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_matched_difficulty as M  # noqa: E402

BOOT, NW = 10000, 32
COMMIT = "7b923e60af99239b876f33c192b736623ab573cf"
BITS = {"f16": 16.0, "q8_0": 8.5, "q5_1": 6.0, "q4_0": 4.5}
TYPES = ["f16", "q8_0", "q5_1", "q4_0"]
GRID_C_QUANT = [("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "f16"), ("f16", "q4_0"), ("q4_0", "q4_0")]
GRID_G_QUANT = [(k, v) for k in TYPES for v in TYPES if (k, v) != ("f16", "f16")]
GRID_C_PAIRS = {("f16", "f16")} | set(GRID_C_QUANT)
GRID_G_PAIRS = {("f16", "f16")} | set(GRID_G_QUANT)
FIELDS = ["source", "model", "hf_repo", "hf_revision", "weights", "device", "engine_commit", "rot", "K", "V", "lang",
          "n_windows", "n_tokens", "n_chars", "nll_base", "nll", "rel", "rel_lo", "rel_hi", "dnll_char", "dnll_char_lo",
          "dnll_char_hi", "R", "R_lo", "R_hi", "bytes_per_token", "v1", "v2lite", "n_ctx"]
MODELS = {
    # slope: n_layer, n_kv_head, head_dim, params, ppl_en_bounds
    "qwen2.5-1.5b": dict(n_layer=28, n_kv=2, hd=128, params=1543714304, ppl_en=(3.0, 150.0)),
    "qwen3-1.7b-base": dict(n_layer=28, n_kv=8, hd=128, params=1720574976, ppl_en=(3.0, 150.0)),
    "llama-3.2-3b": dict(n_layer=28, n_kv=8, hd=128, params=3212749824, ppl_en=(3.0, 150.0)),
    "gemma-3-4b-pt": dict(n_layer=34, n_kv=4, hd=256, params=3880263168, ppl_en=(3.0, 150.0)),
    "eurollm-1.7b": dict(n_layer=24, n_kv=8, hd=128, params=1656850432, ppl_en=(3.0, 150.0)),
    "llama-3.1-8b": dict(n_layer=32, n_kv=8, hd=128, params=8030261248, ppl_en=(2.0, 50.0)),
    "qwen3-0.6b-base": dict(n_layer=28, n_kv=8, hd=128, params=596049920, ppl_en=(3.0, 150.0)),
    "qwen3-4b-base": dict(n_layer=36, n_kv=8, hd=128, params=4022468096, ppl_en=(3.0, 150.0)),
    "llama-3.2-1b": dict(n_layer=16, n_kv=8, hd=64, params=1235814400, ppl_en=(3.0, 150.0)),
    "gemma-3-1b-pt": dict(n_layer=26, n_kv=1, hd=256, params=999885952, ppl_en=(3.0, 150.0)),
    "olmo-2-0425-1b": dict(n_layer=16, n_kv=16, hd=128, params=1484916736, ppl_en=(3.0, 150.0)),
    "smollm2-1.7b": dict(n_layer=24, n_kv=32, hd=64, params=1711376384, ppl_en=(3.0, 150.0)),
}
SET_G = ["qwen2.5-1.5b", "qwen3-1.7b-base", "llama-3.2-3b", "gemma-3-4b-pt", "eurollm-1.7b", "llama-3.1-8b"]
SET_S_EXTRA = ["qwen3-0.6b-base", "qwen3-4b-base", "llama-3.2-1b", "gemma-3-1b-pt", "olmo-2-0425-1b", "smollm2-1.7b"]


def cfg_name(k, v):
    return f"{k}_{v}"


def header(path: pathlib.Path) -> dict:
    first = open(path, encoding="utf-8").readline()
    return {m.group(1): m.group(2).strip('"') for m in re.finditer(r'(\w+)=("[^"]*"|\S+)', first.lstrip("# "))}


def read_scores(path: pathlib.Path, n: int = NW):
    """{window: (n_tokens, nll_sum)} from a score file; validates the expected window count."""
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.startswith("w "):
            _w, i, nt, nll = line.split()[:4]
            out[int(i)] = (int(nt), float(nll))
    assert sorted(out) == list(range(n)), f"incomplete windows in {path}: {len(out)} (expected {n})"
    return out


def ci(values):
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def norm_lang_short(code: str) -> str:
    return code.split("_")[0].lower()


def load_meta(run: pathlib.Path) -> dict:
    p = run / "meta.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    p = run / "kernel_meta.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    raise SystemExit(f"no meta.json or kernel_meta.json in {run}")


def model_info(meta: dict, model: str) -> dict:
    if "models" in meta and model in meta["models"]:
        return meta["models"][model]
    if "results" in meta and model in meta["results"]:
        r = meta["results"][model]
        w = r.get("weights", {}).get("Q8_0", {})
        return dict(hf_repo=r.get("hf_repo"), hf_revision=r.get("hf_revision"), gguf_sha256=w.get("gguf_sha256"),
                    gguf_bytes=w.get("gguf_bytes"), audit=w.get("audit"), source=r.get("source"))
    raise SystemExit(f"model {model} missing from meta")


def v1_gate(run: pathlib.Path, model: str, langs_short: dict) -> dict:
    p = run / "validation" / f"v1_{model}_flores32e13.json"
    if not p.exists():
        return {s: False for s in langs_short}
    j = json.loads(p.read_text(encoding="utf-8"))
    vocab_ok = bool(j.get("n_vocab_equals_hf_rows", False))
    out = {}
    for short in langs_short:
        lr = j.get("langs", {}).get(short, {})
        det_ok = any(lr.get(k) == 32 for k in ("detok_raw_exact", "detok_raw_equal_after_one_leading_space",
                                               "detok_exact", "detok_equal_after_one_leading_space"))
        out[short] = bool(vocab_ok and lr.get("windows") == 32 and lr.get("ids_file_equals_hf_encode") == 32 and det_ok)
    return out


def iter_log_lines(logdir: pathlib.Path, suffix: str = "*.log"):
    for p in sorted(logdir.glob(suffix)):
        yield p, p.read_text(errors="replace")


def inherited_v2lite(run: pathlib.Path, model: str, mi: dict, base_dir: pathlib.Path):
    """A3.2: V2-lite may be inherited from T53 / survey / C5 when the GGUF tensor signature matches and the E13
    f16/f16 EN and UK pooled NLL agree with that run (byte-identical or ratio in [0.999, 1.001])."""
    info = {"checked": False, "ok": False, "reason": None}
    if not (mi.get("audit") or {}).get("tensor_signature_sha256"):
        info["reason"] = "no tensor signature of the new GGUF"
        return info
    new_sig = mi["audit"]["tensor_signature_sha256"]
    survey_meta_p = ROOT / "results" / "2026-12-19_survey" / "meta.json"
    if survey_meta_p.exists():
        smeta = json.loads(survey_meta_p.read_text(encoding="utf-8"))
        sm = smeta.get("models", {}).get(model)
        if sm:
            info["checked"] = True
            old_sig = ((sm.get("weights") or {}).get("Q8_0") or {}).get("audit", {}).get("tensor_signature_sha256")
            if old_sig != new_sig:
                info["reason"] = f"tensor signature differs from survey: {old_sig} vs {new_sig}"
                return info
            v2p = ROOT / "results" / "2026-12-19_survey" / "validation" / f"v2lite_{model}_cuda_q8_0.json"
            if not v2p.exists():
                info["reason"] = "survey v2lite json missing"
                return info
            v2s = json.loads(v2p.read_text(encoding="utf-8"))
            if not v2s.get("passed", False):
                info["reason"] = "survey V2-lite did not pass"
                return info
            sdir = ROOT / "results" / "2026-12-19_survey" / "scores" / "flores32" / f"{model}.cuda.q8_0"
            ratios = {}
            for e13_short, s_short in (("eng", "en"), ("ukr", "uk")):
                new_p = base_dir / "na" / f"f16_f16_{e13_short}.txt"
                old_p = sdir / f"f16_f16_{s_short}.txt"
                if not (new_p.exists() and old_p.exists()):
                    info["reason"] = f"missing score file for {e13_short} ({new_p.exists()}, {old_p.exists()})"
                    return info
                hn, ho = header(new_p), header(old_p)
                if hn.get("ids_sha256") != ho.get("ids_sha256"):
                    info["reason"] = f"ids_sha256 differs {e13_short}: {hn.get('ids_sha256')} vs {ho.get('ids_sha256')}"
                    return info
                a, b = read_scores(new_p), read_scores(old_p)
                na = sum(-a[w][1] for w in range(NW))
                nb = sum(-b[w][1] for w in range(NW))
                ratio = na / nb
                ratios[e13_short] = dict(pooled_ratio=ratio, ids_sha256=hn.get("ids_sha256"))
                if not (0.999 <= ratio <= 1.001):
                    info["reason"] = f"f16/f16 {e13_short} ratio {ratio} outside [0.999, 1.001]"
                    info["ratios"] = ratios
                    return info
            info.update(ok=True, source=f"survey results/2026-12-19_survey ({model}, cuda q8_0)",
                        tensor_signature_sha256=new_sig, f16_ratios=ratios, status="pass_inherited")
            return info
    info["reason"] = info["reason"] or f"{model} not found in survey meta"
    return info


def v2lite_gate(run: pathlib.Path, model: str, mi: dict, ids_meta: dict, v1: dict) -> dict:
    """V2-lite (a)-(e): PPL bounds, determinism f16/f16 windows 0-1, logs/rot gate, GGUF audit, HF base ref."""
    base_dir = run / "scores" / f"{model}.cuda.q8_0"
    out = {"model": model, "checks": {}}
    m = MODELS[model]

    def add(name, ok, info):
        out["checks"][name] = dict(ok=bool(ok), **info)

    # (a) PPL bounds and all-finite on base f16/f16 eng/ukr
    try:
        ppls, ok = {}, True
        for short, bnd in (("eng", m["ppl_en"]), ("ukr", (2.0, 500.0))):
            sc = read_scores(base_dir / "na" / f"f16_f16_{short}.txt")
            tok = sum(v[0] for v in sc.values())
            nll = sum(v[1] for v in sc.values())
            ppl = math.exp(nll / tok) if tok > 0 else float("nan")
            fin = all(math.isfinite(v[1]) for v in sc.values())
            good = bool(math.isfinite(ppl) and fin and bnd[0] <= ppl <= bnd[1])
            ppls[short] = dict(ppl=ppl, bounds=list(bnd), all_finite=fin, ok=good)
            ok = ok and good
        add("a_ppl", ok, ppls)
    except Exception as e:  # noqa: BLE001
        add("a_ppl", False, {"error": repr(e)})

    # (b) determinism repeat of f16/f16 on windows 0-1 for eng/ukr
    try:
        det, ok = {}, True
        for short in ("eng", "ukr"):
            a = read_scores(base_dir / "det" / f"f16_f16_{short}.txt", n=2)
            b = read_scores(base_dir / "na" / f"f16_f16_{short}.txt")
            ws = [0, 1]
            na = sum(-a[w][1] for w in ws)
            nb = sum(-b[w][1] for w in ws)
            ratio = na / nb
            max_dnll = max(abs((-a[w][1]) - (-b[w][1])) for w in ws)
            good = bool(0.999 <= ratio <= 1.001 and max_dnll <= 0.01)
            det[short] = dict(pooled_ratio=ratio, max_abs_window_dNLL=max_dnll, ok=good)
            ok = ok and good
        add("b_determinism", ok, det)
    except Exception as e:  # noqa: BLE001
        add("b_determinism", False, {"error": repr(e)})

    # (c) headers and logs: FA, CUDA KV, splits constant, rot gate, KV buffer coverage
    try:
        headers, splits_by_log, rot_logs, kvbuf_pairs = [], {}, {}, set()
        fa_ok = dev_ok = True
        model_nctx = {v: int(ids_meta["ids_high_nctx"][model][v]) for v in ids_meta["ids_high_nctx"][model]}
        files = []
        for rdir in ("na", "on", "off"):
            for p in sorted((base_dir / rdir).glob("*_*.txt")):
                if rdir == "off" and p.name.startswith("f16_f16_"):
                    continue  # f16/f16 repeat in the rot-off call: used for the on==off gate, not a separate row
                files.append(p)
        for p in files:
            h = header(p)
            headers.append(p)
            fa_ok = fa_ok and h.get("fa") == "1"
            dev_ok = dev_ok and str(h.get("kvdev", "")).startswith("CUDA")
            if h.get("commit") != COMMIT or h.get("backend") != "cuda" or h.get("wtype", "").lower() != "q8_0":
                raise ValueError(f"bad header in {p}: {h}")
            short = h.get("lang")
            full = ids_meta["short_to_full"][short]
            if int(h.get("n_ctx", 0)) != int(model_nctx[full]):
                raise ValueError(f"n_ctx mismatch {p}: header {h.get('n_ctx')} vs A1 {model_nctx[full]}")
            rdir = p.parent.name
            kk, vv = h.get("type_k"), h.get("type_v")
            if rdir == "na":
                if h.get("rot") != "na":
                    raise ValueError(f"expected rot=na in {p}: {h}")
            elif rdir == "on":
                if h.get("rot") != "on" or h.get("rot_disabled") != "0":
                    raise ValueError(f"expected rot=on/rot_disabled=0 in {p}: {h}")
                if (kk != "f16" and int(h.get("n_rot_k", 0)) <= 0) or (vv != "f16" and int(h.get("n_rot_v", 0)) <= 0):
                    raise ValueError(f"expected rotation > 0 for quantized types in {p}: {h}")
            elif rdir == "off":
                if h.get("rot") != "off" or h.get("rot_disabled") != "1" or h.get("n_rot_k") != "0" or h.get("n_rot_v") != "0":
                    raise ValueError(f"expected rot=off with n_rot_k/v=0 in {p}: {h}")
        ident = {}
        for p in sorted((base_dir / "na").glob("f16_f16_*.txt")):
            q = base_dir / "off" / p.name
            if not q.exists():
                raise ValueError(f"missing f16/f16 off copy of {p.name}")
            a_lines = [l for l in open(p, encoding="utf-8") if l.startswith(("w ", "lp "))]
            b_lines = [l for l in open(q, encoding="utf-8") if l.startswith(("w ", "lp "))]
            ident[p.stem.replace("f16_f16_", "")] = bool(a_lines == b_lines)
        identity_ok = bool(ident) and all(ident.values())
        for p, txt in iter_log_lines(base_dir / "logs"):
            gs = [int(x) for x in re.findall(r"graph_splits=(\d+)", txt)]
            if not gs:
                raise ValueError(f"no graph_splits in {p}")
            if len(set(gs)) != 1:
                raise ValueError(f"graph_splits not constant in {p}: {sorted(set(gs))}")
            splits_by_log[str(p)] = sorted(set(gs))[0]
            bufs = re.findall(r"\[llamacpp_score\] (\w+)/(\w+) graph_splits", txt)
            kvbuf_pairs.update((k, v) for k, v in bufs if k in BITS and v in BITS)
            if "_off_" in p.name:
                nk = [int(x) for x in re.findall(r"llama_kv_cache:\s*n_rot_k\s*=\s*(\d+)", txt)]
                nv = [int(x) for x in re.findall(r"llama_kv_cache:\s*n_rot_v\s*=\s*(\d+)", txt)]
                ok = bool("attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)" in txt and nk and nv
                          and all(x == 0 for x in nk) and all(x == 0 for x in nv))
                rot_logs[p.name] = dict(ok=ok, n_rot_k=sorted(set(nk)), n_rot_v=sorted(set(nv)),
                                        force_disabled=1 if "attention rotation force disabled" in txt else 0)
            elif "_on_" in p.name:
                nk = [int(x) for x in re.findall(r"llama_kv_cache:\s*n_rot_k\s*=\s*(\d+)", txt)]
                nv = [int(x) for x in re.findall(r"llama_kv_cache:\s*n_rot_v\s*=\s*(\d+)", txt)]
                ok = bool("attention rotation force disabled" not in txt and (any(x > 0 for x in nk) or any(x > 0 for x in nv)))
                rot_logs[p.name] = dict(ok=ok, n_rot_k=sorted(set(nk)), n_rot_v=sorted(set(nv)),
                                        force_disabled=1 if "attention rotation force disabled" in txt else 0)
        splits_const = len(set(splits_by_log.values())) == 1 if splits_by_log else False
        rot_ok = all(v["ok"] for v in rot_logs.values()) if rot_logs else False
        need_pairs = GRID_G_PAIRS if model in SET_G else GRID_C_PAIRS
        kv_cov_ok = need_pairs.issubset(kvbuf_pairs)
        good = bool(files and fa_ok and dev_ok and splits_const and rot_ok and kv_cov_ok and identity_ok)
        add("c_logs", good, dict(n_files=len(files), fa_on=fa_ok, kvdev_cuda=dev_ok,
                                 splits=sorted(set(splits_by_log.values())), splits_constant=splits_const,
                                 rot_ok=rot_ok, rot_logs=rot_logs, kv_buffer_pairs=sorted(kvbuf_pairs),
                                 kv_buffer_pairs_expected=sorted(need_pairs), kv_buffer_pairs_complete=kv_cov_ok,
                                 f16_on_equals_off=identity_ok, f16_identity=ident))
    except Exception as e:  # noqa: BLE001
        add("c_logs", False, {"error": repr(e)})

    # (d) GGUF audit + sha256
    try:
        sha = mi.get("gguf_sha256")
        au = mi.get("audit") or {}
        good = bool(sha and len(str(sha)) == 64 and au.get("n_tensors") and au.get("types"))
        add("d_gguf", good, dict(sha256=sha, n_tensors=au.get("n_tensors"), types=au.get("types")))
    except Exception as e:  # noqa: BLE001
        add("d_gguf", False, {"error": repr(e)})

    # (e) base f16/f16 against HF reference, windows 0-1 eng/ukr, pooled ratio in [0.99, 1.01];
    # A3.2 inherited V2-lite is used only if the direct HF reference is absent.
    hfdir = run / "hfref" / model
    direct_present = (hfdir / "fp_eng.txt").exists() and (hfdir / "fp_ukr.txt").exists()
    inh = {"checked": False, "ok": False, "reason": "direct HF reference present"}
    if not direct_present:
        inh = inherited_v2lite(run, model, mi, base_dir)
        if inh.get("ok"):
            add("e_hf_ref", True, {"inherited": True, **{k: v for k, v in inh.items() if k != "ok"}})
            out["status"] = "pass_inherited"
            out["inherited_v2lite"] = inh
            return out
    try:
        res, ok = {}, True
        for short in ("eng", "ukr"):
            a = read_scores(base_dir / "na" / f"f16_f16_{short}.txt")
            b = read_scores(hfdir / f"fp_{short}.txt", n=2)
            ws = [0, 1]
            na = sum(-a[w][1] for w in ws)
            nb = sum(-b[w][1] for w in ws)
            ratio = na / nb
            good = bool(0.99 <= ratio <= 1.01)
            res[short] = dict(pooled_ratio_engine_over_hf=ratio, ok=good)
            ok = ok and good
        add("e_hf_ref", ok, dict(res, inheritance_attempt=inh))
    except Exception as e:  # noqa: BLE001
        add("e_hf_ref", False, {"error": repr(e), "inheritance_attempt": inh})

    status = "pass" if all(c.get("ok") for c in out["checks"].values()) else "fail"
    out["status"] = status
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "results" / "2026-12-20_e13_gpu"))
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    ids_meta_raw = json.loads((ROOT / "results" / "2026-12-20_e13" / "ids_meta.json").read_text(encoding="utf-8"))
    meta = load_meta(run)
    models_order = SET_G + SET_S_EXTRA
    # convenience language maps from ids_meta
    all_langs = ids_meta_raw["languages"]
    short_to_full = {norm_lang_short(code): code for code in all_langs}
    ids_high_nctx = {slug: {code: int(v) for code, v in info["n_ctx"].items()}
                     for slug, info in ids_meta_raw["models"].items()}
    ids_meta = dict(ids_meta_raw, short_to_full=short_to_full, ids_high_nctx=ids_high_nctx)

    idx = np.random.default_rng(0).integers(0, NW, size=(BOOT, NW))
    rows = []
    gates = {}
    for model in models_order:
        base_dir = run / "scores" / f"{model}.cuda.q8_0"
        if not base_dir.exists():
            continue
        mi_raw = model_info(meta, model)
        wr = mi_raw.get("weights", {}).get("Q8_0", {}) if isinstance(mi_raw.get("weights"), dict) else {}
        mi = dict(hf_repo=mi_raw.get("hf_repo"), hf_revision=mi_raw.get("hf_revision"),
                  gguf_sha256=wr.get("gguf_sha256") or mi_raw.get("gguf_sha256"),
                  audit=wr.get("audit") or mi_raw.get("audit"))
        m = MODELS[model]
        info_m = ids_meta_raw["models"][model]
        group = info_m["group"]
        var = info_m["bos_variant"]
        per_lang = ids_meta_raw["groups"][group]["variants"][var]["per_lang"]
        v1 = v1_gate(run, model, short_to_full)
        v2 = v2lite_gate(run, model, mi, ids_meta, v1)
        (run / "validation").mkdir(parents=True, exist_ok=True)
        (run / "validation" / f"v2lite_{model}.json").write_text(json.dumps(v2, indent=1) + "\n", encoding="utf-8")
        gates[model] = dict(v1=v1, v2lite=v2["status"], v2_checks={k: v.get("ok") for k, v in v2["checks"].items()})
        if v2["status"] not in ("pass", "pass_inherited"):
            continue
        if not v1.get("eng", False):
            gates[model]["skipped"] = "EN failed V1; no R possible"
            continue

        # EN relative-loss cache per (rot, K, V), always relative to the na f16/f16 EN base
        en_base_sc = read_scores(base_dir / "na" / "f16_f16_eng.txt")
        B_e = np.array([en_base_sc[w][1] for w in range(NW)], dtype=float)
        en_boot = {}
        for rot in ("na", "on", "off"):
            pairs = [("f16", "f16")] if rot == "na" else GRID_G_QUANT
            for k, v in pairs:
                ep = base_dir / rot / f"{cfg_name(k, v)}_eng.txt"
                if not ep.exists():
                    continue
                sc = read_scores(ep)
                C_e = B_e if (k, v) == ("f16", "f16") else np.array([sc[w][1] for w in range(NW)], dtype=float)
                D_e = C_e - B_e
                en_boot[(rot, k, v)] = (100.0 * D_e.sum() / B_e.sum(), 100.0 * D_e[idx].sum(axis=1) / B_e[idx].sum(axis=1))

        for full_code, short in sorted(((code, norm_lang_short(code)) for code in all_langs), key=lambda x: x[1]):
            if not v1.get(short, False):
                continue
            base_p = base_dir / "na" / f"f16_f16_{short}.txt"
            if not base_p.exists():
                continue
            base_sc = read_scores(base_p)
            B = np.array([base_sc[w][1] for w in range(NW)], dtype=float)
            T = np.array([base_sc[w][0] for w in range(NW)], dtype=float)
            chars = np.asarray(per_lang[full_code]["window_chars"], dtype=float)
            assert len(chars) == NW
            n_chars = int(chars.sum())
            n_tokens = int(T.sum())
            n_ctx = int(per_lang[full_code]["n_ctx"])
            cfgs = [("na", "f16", "f16")]
            for rot in ("on", "off"):
                for k, v in GRID_G_QUANT:
                    if (base_dir / rot / f"{cfg_name(k, v)}_{short}.txt").exists():
                        cfgs.append((rot, k, v))

            for rot, k, v in cfgs:
                if (k, v) == ("f16", "f16"):
                    C = B
                else:
                    sc = read_scores(base_dir / rot / f"{cfg_name(k, v)}_{short}.txt")
                    if any(sc[w][0] != base_sc[w][0] for w in range(NW)):
                        raise ValueError(f"token counts differ between base and {k}/{v} for {model}/{short}")
                    C = np.array([sc[w][1] for w in range(NW)], dtype=float)
                D = C - B
                nll_base, nll = float(B.sum()), float(C.sum())
                rel_pt = 100.0 * D.sum() / B.sum()
                rel_boot = 100.0 * D[idx].sum(axis=1) / B[idx].sum(axis=1)
                rel_lo, rel_hi = ci(rel_boot)
                dc_pt = D.sum() / n_chars
                dc_boot = D[idx].sum(axis=1) / chars[idx].sum(axis=1)
                dc_lo, dc_hi = ci(dc_boot)
                if short == "eng":
                    R_pt, R_lo, R_hi = 0.0, 0.0, 0.0
                else:
                    en_pt, en_b = en_boot[(rot, k, v)]
                    R_pt = rel_pt - en_pt
                    R_lo, R_hi = ci(rel_boot - en_b)
                bpt = m["n_layer"] * m["n_kv"] * m["hd"] * (BITS[k] + BITS[v]) / 8.0
                rows.append(dict(
                    source="e13_survey", model=model, hf_repo=mi["hf_repo"], hf_revision=mi["hf_revision"],
                    weights="Q8_0", device="cuda: CUDA0", engine_commit=COMMIT,
                    rot="na" if (k, v) == ("f16", "f16") else rot, K=k, V=v, lang=short,
                    n_windows=NW, n_tokens=n_tokens, n_chars=n_chars, nll_base=nll_base, nll=nll,
                    rel=rel_pt, rel_lo=rel_lo, rel_hi=rel_hi, dnll_char=dc_pt, dnll_char_lo=dc_lo,
                    dnll_char_hi=dc_hi, R=R_pt, R_lo=R_lo, R_hi=R_hi, bytes_per_token=bpt,
                    v1="pass", v2lite=v2["status"], n_ctx=n_ctx,
                ))

    # de-duplicate (defensive) and sort
    seen, uniq = set(), []
    for r in rows:
        key = (r["model"], r["weights"], r["device"], r["rot"], r["K"], r["V"], r["lang"])
        if key in seen:
            raise SystemExit(f"duplicate row {key}")
        seen.add(key)
        uniq.append(r)
    order = {m: i for i, m in enumerate(models_order)}
    uniq.sort(key=lambda r: (order.get(r["model"], 999), r["lang"], {"na": 0, "on": 1, "off": 2}[r["rot"]],
                             TYPES.index(r["K"]), TYPES.index(r["V"])))
    out_csv = run / "table_e13_survey.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(uniq)
    (run / "gates_summary.json").write_text(json.dumps(gates, indent=1) + "\n", encoding="utf-8")
    print(f"table_e13_survey: {len(uniq)} rows, {len(gates)} models; gates: "
          + ", ".join(f"{m}:v2={g['v2lite']}" for m, g in gates.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
