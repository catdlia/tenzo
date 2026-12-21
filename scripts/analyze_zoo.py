#!/usr/bin/env python3
"""ZOO analysis: gates, table_zoo.csv and pre-registered Z1-Z4 verdicts (results/2026-12-22_zoo/PLAN_ZOO.md).

Pre-data choices encoded here before any ZOO score exists:
  * sets: C = base 10 + large dense 7 (slice 1); M = C without family Qwen (means/mean intervals).
    Targeted (Qwen2-1.5B, Qwen2-7B, Bielik-1.5B-v3), MoE and hybrid models are descriptive only and never count in
    Z1/Z3 fractions or Z3/Z4 means; they are listed in the Z2 collapse list if measured.  Literal reading of PLAN:
    Qwen2.5-72B is in C counts (Z1/Z3) but excluded from means (family Qwen); an ex-Qwen count sensitivity is printed.
  * per-model intervals: paired window bootstrap 10,000 resamples, seed 0, shared 32x32 window index matrix
    (E13 A1 pipeline).  Mean intervals: family bootstrap, 10,000 draws, seed 0, families resampled with replacement,
    all contributing models of a sampled family kept (same scheme as paper's over_models(fam=True)).  At least 6
    distinct families are required for a verdict; fewer => no verdict.
  * completeness: every C slot must be closed (valid measured rows for all grid-C configurations on EN+UK, or a
    recorded registry exclusion).  Otherwise no Z1/Z3/Z4 verdicts, coverage only.  Level-2 languages are descriptive.
  * rotation-incapable models (head_dim varies across layers; pre-declared in models.json from llama-kv-cache.cpp):
    kept in Z1/Z4 (effective pin default), excluded from the Z3 on/off pair set (on == off identically).
  * Z1: R_UK interval at q8_0/q8_0 on wholly inside [-0.2, +0.2] pp => inside; wholly outside => outside; else
    straddling.  Confirmed iff inside / n >= 0.8 and outside == 0 (same C denominator; over the same set).
  * Z2: lower 95% CI bound of rel_EN at q4_0/f16 on > 10 pp (list only, no verdict; predictions reported).
  * Z3: d = rel_UK(on) - rel_UK(off) at q4_0/q4_0; fraction d < 0 over pair-complete C (rot-capable) >= 0.8;
    mean over pair-complete M, family-bootstrap upper bound < 0 => confirmed; else not_confirmed (no refuted branch).
  * Z4: mean R_UK at q4_0/q4_0 on over M; family-bootstrap CI; confirmed if lower > 0 (checked first), else
    refuted if upper < 0.05 pp, else inconclusive; median printed alongside.

Inputs are committed score files / validation JSONs / hfref under --run, registry models.json + ids_meta.json, and an
optional external large-table CSV (same E13 columns) if a Colab agent provides it.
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
DEFAULT_RUN = ROOT / "results" / "2026-12-22_zoo"
REG_PATH = ROOT / "results" / "2026-12-22_zoo" / "models.json"
IDS_PATH = ROOT / "results" / "2026-12-22_zoo" / "ids_meta.json"
PIN = "7b923e60af99239b876f33c192b736623ab573cf"
BOOT, NW = 10000, 32
BITS = {"f16": 16.0, "q8_0": 8.5, "q5_1": 6.0, "q4_0": 4.5}
GRID_C_QUANT = [("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "f16"), ("f16", "q4_0"), ("q4_0", "q4_0")]
TYPES = ["f16", "q8_0", "q5_1", "q4_0"]
FIELDS = ["source", "model", "hf_repo", "hf_revision", "weights", "device", "engine_commit", "rot", "K", "V", "lang",
          "n_windows", "n_tokens", "n_chars", "nll_base", "nll", "rel", "rel_lo", "rel_hi", "dnll_char", "dnll_char_lo",
          "dnll_char_hi", "R", "R_lo", "R_hi", "bytes_per_token", "v1", "v2lite", "n_ctx"]
LANGS = ["eng", "ukr", "deu", "bul", "pol", "ces", "tur", "ell"]
SHORT_TO_FULL = {"eng": "eng_Latn", "ukr": "ukr_Cyrl", "deu": "deu_Latn", "bul": "bul_Cyrl",
                 "pol": "pol_Latn", "ces": "ces_Latn", "tur": "tur_Latn", "ell": "ell_Grek"}
# Architectures not present in the earlier project results (survey/T53/C5/ggmlbridge): HF base reference required.
HFREF_REQUIRED = {"apertus-8b", "gemma-4-12b", "glm-4-9b", "granite-3.3-8b", "phi-4-14b", "smollm3-3b"}


# ------------------------------------------------------------------ score / metadata I/O
def read_scores(path: pathlib.Path, n: int = NW) -> dict[int, tuple[int, float]]:
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.startswith("w "):
            _w, i, nt, nll = line.split()[:4]
            out[int(i)] = (int(nt), float(nll))
    assert sorted(out) == list(range(n)), f"incomplete windows in {path}: {len(out)} (expected {n})"
    return out


def parse_header(path: pathlib.Path) -> dict:
    first = open(path, encoding="utf-8").readline()
    return {m.group(1): m.group(2).strip('"') for m in re.finditer(r'(\w+)=("[^"]*"|\S+)', first.lstrip("# "))}


def ci95(x) -> list[float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return [float("nan"), float("nan")]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def win_idx(seed: int = 0, n: int = NW) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(BOOT, n))


def family_bootstrap_mean(values: dict[str, float], families: dict[str, str], seed: int = 0,
                          boot: int = BOOT) -> dict:
    """Resample families with replacement; each draw keeps all contributing models of sampled families."""
    vals = {m: float(v) for m, v in values.items() if m in families and math.isfinite(float(v))}
    if not vals:
        return dict(n=0, families=[], mean=float("nan"), median=float("nan"), ci=[float("nan"), float("nan")],
                    boot_lo=float("nan"), boot_hi=float("nan"))
    fams = sorted({families[m] for m in vals})
    fam_sum = np.array([sum(vals[m] for m in vals if families[m] == f) for f in fams], dtype=float)
    fam_n = np.array([sum(1 for m in vals if families[m] == f) for f in fams], dtype=float)
    rng = np.random.default_rng(seed)
    F = rng.integers(0, len(fams), size=(boot, len(fams)))
    M = np.zeros((boot, len(fams)), dtype=float)
    rows = np.repeat(np.arange(boot), len(fams))
    np.add.at(M, (rows, F.ravel()), 1.0)
    draws = (M @ fam_sum) / (M @ fam_n)
    lo, hi = ci95(draws)
    return dict(n=len(vals), families=fams, n_families=len(fams),
                mean=float(np.mean(list(vals.values()))),
                median=float(np.median(list(vals.values()))), ci=[lo, hi], draws=draws,
                boot_lo=lo, boot_hi=hi)


# ------------------------------------------------------------------ gates
def v1_gate(run: pathlib.Path, slug: str) -> dict:
    p = run / "validation" / f"v1_{slug}_flores32zoo.json"
    out = {"present": p.exists(), "vocab_ok": False, "langs": {s: False for s in LANGS}}
    if not p.exists():
        return out
    j = json.loads(p.read_text(encoding="utf-8"))
    vocab_ok = bool(j.get("n_vocab_equals_hf_rows", False))
    out["vocab_ok"] = vocab_ok
    for s in LANGS:
        lr = j.get("langs", {}).get(s, {})
        det_ok = any(lr.get(k) == 32 for k in (
            "detok_raw_exact", "detok_raw_equal_after_one_leading_space",
            "detok_exact", "detok_equal_after_one_leading_space"))
        out["langs"][s] = bool(vocab_ok and lr.get("windows") == 32
                               and lr.get("ids_file_equals_hf_encode") == 32 and det_ok)
    out["v1_ok_all"] = all(out["langs"].values())
    out["raw"] = j
    return out


def model_info(meta: dict, slug: str) -> dict:
    m = (meta or {}).get("models", {}).get(slug)
    if m:
        w = (m.get("weights") or {}).get("Q8_0") or {}
        return dict(hf_repo=m.get("hf_repo"), hf_revision=m.get("hf_revision"),
                    gguf_sha256=w.get("gguf_sha256"), audit=w.get("audit"),
                    done=m.get("done"), stopped=m.get("stopped"), error=m.get("error"))
    r = (meta or {}).get("results", {}).get(slug)
    if r:
        w = (r.get("weights") or {}).get("Q8_0") or {}
        return dict(hf_repo=r.get("hf_repo"), hf_revision=r.get("hf_revision"),
                    gguf_sha256=w.get("gguf_sha256"), audit=w.get("audit"), done=r.get("done"))
    return {}


def v2lite_gate(run: pathlib.Path, slug: str, rec: dict, ids_meta: dict, meta: dict, v1: dict) -> dict:
    base_dir = run / "scores" / f"{slug}.cuda.q8_0"
    out = {"model": slug, "checks": {}}

    def add(name, ok, info):
        out["checks"][name] = dict(ok=bool(ok), **info)

    passed_langs = [s for s in LANGS if v1["langs"].get(s, False)]
    if "eng" not in passed_langs or "ukr" not in passed_langs:
        add("v1_en_uk", False, {"passed_langs": passed_langs})
    else:
        add("v1_en_uk", True, {"passed_langs": passed_langs})

    # (a) pooled PPL bounds and all-finite on base f16/f16 eng/ukr
    try:
        params = float(rec.get("safetensors_params") or 0)
        en_b = (2.0, 50.0) if params >= 7e9 else (3.0, 150.0)
        ppls, ok = {}, True
        for short, bnd in (("eng", en_b), ("ukr", (2.0, 500.0))):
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

    # (b) determinism repeat of f16/f16 windows 0-1
    try:
        det, ok = {}, True
        for short in ("eng", "ukr"):
            a = read_scores(base_dir / "det" / f"f16_f16_{short}.txt", n=2)
            b = read_scores(base_dir / "na" / f"f16_f16_{short}.txt")
            ws = [0, 1]
            na = sum(a[w][1] for w in ws)
            nb = sum(b[w][1] for w in ws)
            ratio = na / nb
            max_d = max(abs(a[w][1] - b[w][1]) for w in ws)
            good = bool(0.999 <= ratio <= 1.001 and max_d <= 0.01)
            det[short] = dict(pooled_ratio=ratio, max_abs_window_dNLL=max_d, ok=good)
            ok = ok and good
        add("b_determinism", ok, det)
    except Exception as e:  # noqa: BLE001
        add("b_determinism", False, {"error": repr(e)})

    # (c) headers, logs, rotation proof, coverage of grid C, f16 identity
    try:
        rot_supported = bool(rec.get("rotation_supported", True))
        per_lang = ids_meta["models"][slug]["per_lang"]
        splits_by_log, rot_logs, kvbuf_pairs = {}, {}, set()
        fa_ok = dev_ok = files_ok = True
        n_files = 0
        for short in passed_langs:
            full = SHORT_TO_FULL[short]
            want_nctx = int(per_lang[full]["n_ctx"])
            expected = [("na", "f16", "f16")] + [("on", k, v) for k, v in GRID_C_QUANT] + \
                       [("off", k, v) for k, v in GRID_C_QUANT]
            for rot, k, v in expected:
                p = base_dir / rot / f"{k}_{v}_{short}.txt"
                if not p.exists():
                    raise ValueError(f"missing score file {p}")
                n_files += 1
                h = parse_header(p)
                fa_ok = fa_ok and h.get("fa") == "1"
                dev_ok = dev_ok and str(h.get("kvdev", "")).startswith("CUDA")
                if h.get("commit") != PIN or h.get("backend") != "cuda" or h.get("wtype", "").lower() != "q8_0":
                    raise ValueError(f"bad header {p}: {h}")
                if int(h.get("n_ctx", 0)) != want_nctx:
                    raise ValueError(f"n_ctx mismatch {p}: header {h.get('n_ctx')} vs ids_meta {want_nctx}")
                if h.get("type_k") != k or h.get("type_v") != v:
                    raise ValueError(f"type mismatch {p}: {h.get('type_k')}/{h.get('type_v')} != {k}/{v}")
                if rot == "na":
                    if h.get("rot") != "na" or int(h.get("n_rot_k", 0)) != 0 or int(h.get("n_rot_v", 0)) != 0:
                        raise ValueError(f"expected rot=na, n_rot=0 in {p}: {h}")
                elif rot == "on":
                    if h.get("rot") != "on" or h.get("rot_disabled") != "0":
                        raise ValueError(f"expected rot=on/rot_disabled=0 in {p}: {h}")
                    if rot_supported:
                        if (k != "f16" and int(h.get("n_rot_k", 0)) <= 0) or \
                           (v != "f16" and int(h.get("n_rot_v", 0)) <= 0):
                            raise ValueError(f"rotation not active for quantized type in {p}: {h}")
                    else:
                        if int(h.get("n_rot_k", 0)) != 0 or int(h.get("n_rot_v", 0)) != 0:
                            raise ValueError(f"rot-incapable model expected n_rot=0 in {p}: {h}")
                elif rot == "off":
                    if h.get("rot") != "off" or h.get("rot_disabled") != "1" or h.get("n_rot_k") != "0" \
                            or h.get("n_rot_v") != "0":
                        raise ValueError(f"expected rot=off/n_rot=0 in {p}: {h}")
        ident = {}
        for short in passed_langs:
            p, q = base_dir / "na" / f"f16_f16_{short}.txt", base_dir / "off" / f"f16_f16_{short}.txt"
            a_lines = [l for l in open(p, encoding="utf-8") if l.startswith(("w ", "lp "))]
            b_lines = [l for l in open(q, encoding="utf-8") if l.startswith(("w ", "lp "))]
            ident[short] = bool(a_lines == b_lines)
        identity_ok = bool(ident) and all(ident.values())
        for p in sorted((base_dir / "logs").glob("*.log")):
            txt = p.read_text(errors="replace")
            gs = [int(x) for x in re.findall(r"graph_splits=(\d+)", txt)]
            if not gs:
                raise ValueError(f"no graph_splits in {p}")
            if len(set(gs)) != 1:
                raise ValueError(f"graph_splits not constant in {p}: {sorted(set(gs))}")
            splits_by_log[p.name] = sorted(set(gs))[0]
            for k, v in re.findall(r"\[llamacpp_score\] (\w+)/(\w+) graph_splits", txt):
                if k in BITS and v in BITS:
                    kvbuf_pairs.add((k, v))
            if "_off_" in p.name:
                nk = [int(x) for x in re.findall(r"llama_kv_cache:\s*n_rot_k\s*=\s*(\d+)", txt)]
                nv = [int(x) for x in re.findall(r"llama_kv_cache:\s*n_rot_v\s*=\s*(\d+)", txt)]
                ok = bool("attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)" in txt and nk and nv
                          and all(x == 0 for x in nk) and all(x == 0 for x in nv))
                rot_logs[p.name] = dict(ok=ok, n_rot_k=sorted(set(nk)), n_rot_v=sorted(set(nv)))
            elif "_on_" in p.name:
                nk = [int(x) for x in re.findall(r"llama_kv_cache:\s*n_rot_k\s*=\s*(\d+)", txt)]
                nv = [int(x) for x in re.findall(r"llama_kv_cache:\s*n_rot_v\s*=\s*(\d+)", txt)]
                if rot_supported:
                    ok = bool("attention rotation force disabled" not in txt
                              and (any(x > 0 for x in nk) or any(x > 0 for x in nv)))
                else:
                    ok = bool("attention rotation force disabled" not in txt
                              and nk and nv and all(x == 0 for x in nk) and all(x == 0 for x in nv))
                rot_logs[p.name] = dict(ok=ok, n_rot_k=sorted(set(nk)), n_rot_v=sorted(set(nv)))
        splits_const = len(set(splits_by_log.values())) == 1 if splits_by_log else False
        rot_ok = all(v["ok"] for v in rot_logs.values()) if rot_logs else False
        need_pairs = {("f16", "f16")} | set(GRID_C_QUANT)
        # f16/f16 is not logged in a KV-buffer marker for some calls; require the five quantized C pairs
        kv_cov_ok = set(GRID_C_QUANT).issubset(kvbuf_pairs)
        good = bool(n_files and fa_ok and dev_ok and splits_const and rot_ok and kv_cov_ok and identity_ok)
        add("c_logs", good, dict(n_files=n_files, fa_on=fa_ok, kvdev_cuda=dev_ok,
                                 splits=sorted(set(splits_by_log.values())), splits_constant=splits_const,
                                 rot_ok=rot_ok, rotation_supported=rot_supported,
                                 n_rot_logs=len(rot_logs), kv_buffer_pairs=sorted(kvbuf_pairs),
                                 kv_buffer_pairs_complete=kv_cov_ok, f16_on_equals_off=identity_ok,
                                 f16_identity=ident))
    except Exception as e:  # noqa: BLE001
        add("c_logs", False, {"error": repr(e)})

    # (d) GGUF audit and sha256
    try:
        mi = model_info(meta, slug)
        sha = mi.get("gguf_sha256")
        au = mi.get("audit") or {}
        good = bool(sha and len(str(sha)) == 64 and au.get("n_tensors") and au.get("types"))
        add("d_gguf", good, dict(sha256=sha, n_tensors=au.get("n_tensors"), types=au.get("types")))
    except Exception as e:  # noqa: BLE001
        add("d_gguf", False, {"error": repr(e)})

    # (e) HF f16/f16 base check on windows 0-1 EN/UK for architectures new to the project
    if slug in HFREF_REQUIRED:
        try:
            hfdir = run / "hfref" / slug
            res, ok = {}, True
            for short in ("eng", "ukr"):
                a = read_scores(base_dir / "na" / f"f16_f16_{short}.txt")
                b = read_scores(hfdir / f"fp_{short}.txt", n=2)
                ws = [0, 1]
                na = sum(a[w][1] for w in ws)
                nb = sum(b[w][1] for w in ws)
                ratio = na / nb
                good = bool(0.99 <= ratio <= 1.01)
                res[short] = dict(pooled_ratio_engine_over_hf=ratio, ok=good)
                ok = ok and good
            add("e_hf_ref", ok, res)
        except Exception as e:  # noqa: BLE001
            add("e_hf_ref", False, {"error": repr(e), "required_architecture": True})
    else:
        add("e_hf_ref", True, {"required_architecture": False, "note": "architecture already present in earlier project results"})

    out["status"] = "pass" if all(c.get("ok") for c in out["checks"].values()) else "fail"
    return out


# ------------------------------------------------------------------ table
def build_rows(run: pathlib.Path, slug: str, rec: dict, ids_meta: dict, v1: dict, idx: np.ndarray) -> list[dict]:
    base_dir = run / "scores" / f"{slug}.cuda.q8_0"
    per_lang = ids_meta["models"][slug]["per_lang"]
    passed = [s for s in LANGS if v1["langs"].get(s, False)]
    if not passed:
        return []
    en_boot = {}
    for rot in ("na", "on", "off"):
        pairs = [("f16", "f16")] if rot == "na" else GRID_C_QUANT
        for k, v in pairs:
            p = base_dir / rot / f"{k}_{v}_eng.txt"
            if not p.exists():
                continue
            sc = read_scores(p)
            base = base_dir / "na" / "f16_f16_eng.txt"
            bsc = read_scores(base)
            B = np.array([bsc[w][1] for w in range(NW)], float)
            C = B if (k, v) == ("f16", "f16") else np.array([sc[w][1] for w in range(NW)], float)
            D = C - B
            en_boot[(rot, k, v)] = (100.0 * D.sum() / B.sum(), 100.0 * D[idx].sum(axis=1) / B[idx].sum(axis=1))
    rows = []
    for short in passed:
        full = SHORT_TO_FULL[short]
        pl = per_lang[full]
        base_p = base_dir / "na" / f"f16_f16_{short}.txt"
        if not base_p.exists():
            continue
        bsc = read_scores(base_p)
        B = np.array([bsc[w][1] for w in range(NW)], float)
        T = np.array([bsc[w][0] for w in range(NW)], float)
        chars = np.asarray(pl["window_chars"], float)
        n_chars = int(chars.sum())
        n_tokens = int(T.sum())
        n_ctx = int(pl["n_ctx"])
        cfgs = [("na", "f16", "f16")]
        for rot in ("on", "off"):
            for k, v in GRID_C_QUANT:
                if (base_dir / rot / f"{k}_{v}_{short}.txt").exists():
                    cfgs.append((rot, k, v))
        for rot, k, v in cfgs:
            if (k, v) == ("f16", "f16") and rot == "na":
                C = B
            else:
                sc = read_scores(base_dir / rot / f"{k}_{v}_{short}.txt")
                if any(sc[w][0] != bsc[w][0] for w in range(NW)):
                    raise ValueError(f"token counts differ between base and {k}/{v} for {slug}/{short}")
                C = np.array([sc[w][1] for w in range(NW)], float)
            D = C - B
            rel_pt = 100.0 * D.sum() / B.sum()
            rel_b = 100.0 * D[idx].sum(axis=1) / B[idx].sum(axis=1)
            rel_lo, rel_hi = ci95(rel_b)
            dc_pt = D.sum() / n_chars
            dc_b = D[idx].sum(axis=1) / chars[idx].sum(axis=1)
            dc_lo, dc_hi = ci95(dc_b)
            if short == "eng":
                R_pt, R_lo, R_hi = 0.0, 0.0, 0.0
            else:
                en_pt, en_b = en_boot[(rot, k, v)]
                R_pt = rel_pt - en_pt
                R_lo, R_hi = ci95(rel_b - en_b)
            bpt = float(rec["kv_elems_per_token"]) * (BITS[k] + BITS[v]) / 8.0
            rows.append(dict(
                source="zoo", model=slug, hf_repo=rec["hf_repo"], hf_revision=rec["hf_revision"],
                weights="Q8_0", device="cuda: CUDA0", engine_commit=PIN,
                rot="na" if (k, v) == ("f16", "f16") else rot, K=k, V=v, lang=short,
                n_windows=NW, n_tokens=n_tokens, n_chars=n_chars,
                nll_base=float(B.sum()), nll=float(C.sum()),
                rel=float(rel_pt), rel_lo=float(rel_lo), rel_hi=float(rel_hi),
                dnll_char=float(dc_pt), dnll_char_lo=float(dc_lo), dnll_char_hi=float(dc_hi),
                R=float(R_pt), R_lo=float(R_lo), R_hi=float(R_hi), bytes_per_token=float(bpt),
                v1="pass", v2lite="pass", n_ctx=n_ctx,
            ))
    return rows


# ------------------------------------------------------------------ verdicts (pure functions on rows)
def row_map(rows: list[dict]) -> dict:
    out = {}
    for r in rows:
        if str(r.get("weights", "Q8_0")).lower() != "q8_0":
            continue
        key = (r["model"], r["rot"], r["K"], r["V"], r["lang"])
        if key in out:
            raise ValueError(f"duplicate row {key}")
        out[key] = r
    return out


def slot_models(registry: dict) -> dict:
    models = registry["models"]
    base = [s for s, r in models.items() if r["role"] == "base"]
    targeted = [s for s, r in models.items() if r["role"] == "targeted"]
    large = [s for s, r in models.items() if r["role"] == "large"]
    desc = [s for s, r in models.items() if r["role"] == "large_descriptive"]
    C = base + large
    M = [s for s in C if models[s]["family"] != "Qwen"]
    return dict(base=base, targeted=targeted, large=large, desc=desc, C=C, M=M)


def classify_z1(r: dict) -> str:
    lo, hi = float(r["R_lo"]), float(r["R_hi"])
    if lo >= -0.2 and hi <= 0.2:
        return "inside"
    if hi < -0.2 or lo > 0.2:
        return "outside"
    return "straddling"


def required_rows_present(rmap: dict, slug: str, langs=("eng", "ukr")) -> bool:
    for lang in langs:
        if (slug, "na", "f16", "f16", lang) not in rmap:
            return False
        for rot in ("on", "off"):
            for k, v in GRID_C_QUANT:
                if (slug, rot, k, v, lang) not in rmap:
                    return False
    return True


def compute_verdicts(rows: list[dict], registry: dict, complete: bool) -> dict:
    models = registry["models"]
    fam = {s: r["family"] for s, r in models.items()}
    role = {s: r["role"] for s, r in models.items()}
    sm = slot_models(registry)
    rmap = row_map([r for r in rows if str(r.get("v1", "pass")) == "pass"
                    and str(r.get("v2lite", "pass")) in ("pass", "pass_inherited", "")])
    coverage = dict(
        C_slots=sm["C"], M_slots=sm["M"], targeted=sm["targeted"], large_descriptive=sm["desc"],
        models_in_table=sorted({r["model"] for r in rows}),
    )
    missing_C = [m for m in sm["C"] if not required_rows_present(rmap, m)
                 and not models[m].get("excluded_reason")]
    coverage["missing_C_slots"] = missing_C
    if not complete or missing_C:
        complete = False

    # Z1 (all C models; Qwen2.5-72B included in C counts, excluded from ex-Qwen sensitivity)
    z1_rows = []
    for m in sm["C"]:
        r = rmap.get((m, "on", "q8_0", "q8_0", "ukr"))
        if not r:
            continue
        z1_rows.append(dict(model=m, family=fam[m], R=float(r["R"]), R_lo=float(r["R_lo"]),
                            R_hi=float(r["R_hi"]), category=classify_z1(r)))
    z1_inside = sum(x["category"] == "inside" for x in z1_rows)
    z1_outside = sum(x["category"] == "outside" for x in z1_rows)
    z1_n = len(z1_rows)
    z1_frac = z1_inside / z1_n if z1_n else float("nan")
    z1_fams = sorted({x["family"] for x in z1_rows})
    z1_sens_rows = [x for x in z1_rows if x["family"] != "Qwen"]
    z1_sens_inside = sum(x["category"] == "inside" for x in z1_sens_rows)
    z1_sens_out = sum(x["category"] == "outside" for x in z1_sens_rows)
    z1_sens_frac = z1_sens_inside / len(z1_sens_rows) if z1_sens_rows else float("nan")

    # Z2 collapse list (all measured models/roles; rel_EN q4_0/f16 rot on lower bound > 10%)
    z2_list = []
    seen = set()
    for r in rows:
        if r["model"] in seen:
            continue
        if r["rot"] != "on" or r["K"] != "q4_0" or r["V"] != "f16" or r["lang"] != "eng":
            continue
        seen.add(r["model"])
        if float(r["rel_lo"]) > 10.0:
            z2_list.append(dict(model=r["model"], family=fam.get(r["model"], "?"),
                                role=role.get(r["model"], "?"),
                                rel_EN=float(r["rel"]), rel_EN_lo=float(r["rel_lo"]),
                                rel_EN_hi=float(r["rel_hi"])))
    q_r = next((r for r in rows if r["model"] == "qwen2-1.5b" and r["rot"] == "on"
                and r["K"] == "q4_0" and r["V"] == "f16" and r["lang"] == "eng"), None)
    base_collapse = [x["model"] for x in z2_list if role.get(x["model"]) == "base"]
    pred_z2 = {
        "qwen2_1.5b_measured": q_r is not None,
        "qwen2_1.5b_collapses": (bool(float(q_r["rel_lo"]) > 10.0) if q_r else None),
        "base_collapse_models": base_collapse,
        "base_no_collapse": (len(base_collapse) == 0 and all(
            any(r["model"] == b and r["rot"] == "on" and r["K"] == "q4_0" and r["V"] == "f16"
                and r["lang"] == "eng" for r in rows) for b in sm["base"])),
    }

    # Z3 rotation helps Ukrainian at q4_0/q4_0: d = rel_UK(on) - rel_UK(off)
    z3_per, z3_vals_M = [], {}
    rot_incapable = [m for m in sm["C"] if not models[m].get("rotation_supported", True)]
    for m in sm["C"]:
        if not models[m].get("rotation_supported", True):
            continue
        a = rmap.get((m, "on", "q4_0", "q4_0", "ukr"))
        b = rmap.get((m, "off", "q4_0", "q4_0", "ukr"))
        if not a or not b:
            continue
        d = float(a["rel"]) - float(b["rel"])
        z3_per.append(dict(model=m, family=fam[m], d_rel_UK=d, negative=bool(d < 0),
                           on_rel_UK=float(a["rel"]), off_rel_UK=float(b["rel"])))
        if m in sm["M"]:
            z3_vals_M[m] = d
    z3_neg = sum(x["negative"] for x in z3_per)
    z3_frac = z3_neg / len(z3_per) if z3_per else float("nan")
    z3_mean = family_bootstrap_mean(z3_vals_M, fam)

    # Z4 gap at 4 bits: mean R_UK at q4_0/q4_0 on over M; family bootstrap
    z4_vals = {}
    for m in sm["M"]:
        r = rmap.get((m, "on", "q4_0", "q4_0", "ukr"))
        if r:
            z4_vals[m] = float(r["R"])
    z4_mean = family_bootstrap_mean(z4_vals, fam)

    verdicts = None
    if complete:
        z1_conf = bool(z1_n > 0 and z1_frac >= 0.8 and z1_outside == 0)
        z3_conf = bool(len(z3_per) > 0 and z3_frac >= 0.8 and z3_mean["ci"][1] < 0.0)
        if len(z1_fams) < 6:
            z1_v, z1_v_uk = "no_verdict_lt6_families", "Вердикту немає (<6 родин)"
        else:
            z1_v = "confirmed" if z1_conf else "not_confirmed"
            z1_v_uk = "Підтверджено" if z1_conf else "Не підтверджено"
        if z3_mean["n_families"] < 6:
            z3_v, z3_v_uk = "no_verdict_lt6_families", "Вердикту немає (<6 родин)"
        else:
            z3_v = "confirmed" if z3_conf else "not_confirmed"
            z3_v_uk = "Підтверджено" if z3_conf else "Не підтверджено"
        if z4_mean["n_families"] < 6:
            z4_v = "no_verdict_lt6_families"
        elif z4_mean["ci"][0] > 0.0:
            z4_v = "confirmed"
        elif z4_mean["ci"][1] < 0.05:
            z4_v = "refuted"
        else:
            z4_v = "inconclusive"
        z4_v_uk = {"confirmed": "Підтверджено", "refuted": "Спростовано",
                   "inconclusive": "Невизначено",
                   "no_verdict_lt6_families": "Вердикту немає (<6 родин)"}[z4_v]
        verdicts = dict(
            Z1=dict(verdict=z1_v, verdict_uk=z1_v_uk,
                    n=z1_n, inside=z1_inside, outside=z1_outside,
                    straddling=z1_n - z1_inside - z1_outside,
                    fraction_inside=z1_frac, families=z1_fams,
                    min_6_families=bool(len(z1_fams) >= 6),
                    models=z1_rows,
                    sensitivity_ex_qwen=dict(n=len(z1_sens_rows), inside=z1_sens_inside,
                                             outside=z1_sens_out, fraction_inside=z1_sens_frac)),
            Z3=dict(verdict=z3_v, verdict_uk=z3_v_uk,
                    n=len(z3_per), negative=z3_neg, fraction_negative=z3_frac,
                    mean=z3_mean["mean"], mean_ci=z3_mean["ci"], n_families=z3_mean["n_families"],
                    families=z3_mean["families"], models=z3_per,
                    rot_incapable_excluded=rot_incapable,
                    note="no refuted branch in PLAN_ZOO; anything else is not_confirmed"),
            Z4=dict(verdict=z4_v, verdict_uk=z4_v_uk,
                    mean=z4_mean["mean"], mean_ci=z4_mean["ci"], median=z4_mean["median"],
                    n=z4_mean["n"], n_families=z4_mean["n_families"], families=z4_mean["families"],
                    values=z4_vals,
                    rule_precedence="confirmed if lower>0, else refuted if upper<0.05, else inconclusive"),
        )
    return dict(complete=bool(complete), coverage=coverage,
                summary=dict(Z1=dict(n=z1_n, inside=z1_inside, outside=z1_outside,
                                     fraction_inside=z1_frac, families=z1_fams,
                                     sensitivity_ex_qwen=dict(n=len(z1_sens_rows), inside=z1_sens_inside,
                                                              outside=z1_sens_out,
                                                              fraction_inside=z1_sens_frac)),
                             Z2=dict(collapse=z2_list, prediction=pred_z2),
                             Z3=dict(n=len(z3_per), negative=z3_neg, fraction_negative=z3_frac,
                                     mean=z3_mean["mean"], mean_ci=z3_mean["ci"],
                                     n_families=z3_mean["n_families"],
                                     rot_incapable_excluded=rot_incapable),
                             Z4=dict(mean=z4_mean["mean"], mean_ci=z4_mean["ci"],
                                     median=z4_mean["median"], n=z4_mean["n"],
                                     n_families=z4_mean["n_families"])),
                verdicts=verdicts)


# ------------------------------------------------------------------ main pipeline
def load_large_csv(path: pathlib.Path | None) -> list[dict]:
    if not path or not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("weights", "Q8_0").lower() != "q8_0":
                continue
            if r.get("v1", "pass") != "pass" or r.get("v2lite", "pass") not in ("pass", "pass_inherited"):
                continue
            q = dict(r)
            for k in ("n_windows", "n_tokens", "n_chars", "n_ctx"):
                q[k] = int(float(q[k]))
            for k in ("nll_base", "nll", "rel", "rel_lo", "rel_hi", "dnll_char", "dnll_char_lo",
                      "dnll_char_hi", "R", "R_lo", "R_hi", "bytes_per_token"):
                q[k] = float(q[k])
            out.append(q)
    return out


def run_analysis(run: pathlib.Path, large_csv: pathlib.Path | None = None, write: bool = True) -> dict:
    registry = json.loads((ROOT / "results" / "2026-12-22_zoo" / "models.json").read_text(encoding="utf-8"))
    ids_meta = json.loads(IDS_PATH.read_text(encoding="utf-8"))
    meta_path = run / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    idx = win_idx(0)
    rows, gates = [], {}
    for slug, rec in registry["models"].items():
        if rec["role"] not in ("base", "targeted"):
            continue
        base_dir = run / "scores" / f"{slug}.cuda.q8_0"
        if not base_dir.exists():
            gates[slug] = dict(v1=None, v2lite="missing", present=False)
            continue
        v1 = v1_gate(run, slug)
        v2 = v2lite_gate(run, slug, rec, ids_meta, meta, v1)
        if write:
            (run / "validation").mkdir(parents=True, exist_ok=True)
            (run / "validation" / f"v2lite_{slug}.json").write_text(json.dumps(v2, indent=1) + "\n", encoding="utf-8")
        gates[slug] = dict(v1=v1["langs"], v1_present=v1["present"], v2lite=v2["status"],
                           v2_checks={k: v["ok"] for k, v in v2["checks"].items()}, present=True)
        if v2["status"] != "pass" or not v1["langs"].get("eng", False):
            continue
        rows.extend(build_rows(run, slug, rec, ids_meta, v1, idx))
    if large_csv is None:
        default_large = run / "table_zoo_large.csv"
        if default_large.exists():
            large_csv = default_large
    large_rows = load_large_csv(large_csv)
    rows.extend(large_rows)
    # deduplicate and sort
    seen, uniq = set(), []
    for r in rows:
        key = (r["model"], r["weights"], r["device"], r["rot"], r["K"], r["V"], r["lang"])
        if key in seen:
            raise SystemExit(f"duplicate row {key}")
        seen.add(key)
        uniq.append(r)
    order = {s: i for i, s in enumerate(registry["models"])}
    uniq.sort(key=lambda r: (order.get(r["model"], 999), r["lang"], {"na": 0, "on": 1, "off": 2}[r["rot"]],
                             TYPES.index(r["K"]), TYPES.index(r["V"])))
    if write:
        with open(run / "table_zoo.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(uniq)
        (run / "gates_summary.json").write_text(json.dumps(gates, indent=1) + "\n", encoding="utf-8")
    rmap = row_map(uniq)
    sm = slot_models(registry)
    missing_C = []
    for m in sm["C"]:
        if registry["models"][m].get("excluded_reason") or registry["models"][m].get("excluded", False):
            continue
        if not required_rows_present(rmap, m):
            missing_C.append(m)
    complete = not missing_C
    res = compute_verdicts(uniq, registry, complete)
    res["missing_C_slots"] = missing_C
    res["large_csv"] = str(large_csv) if large_csv else None
    res["large_rows"] = len(large_rows)
    res["gates"] = gates
    res["n_rows"] = len(uniq)
    if write:
        (run / "verdict_zoo.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(DEFAULT_RUN))
    ap.add_argument("--large-csv", default=None)
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    res = run_analysis(pathlib.Path(a.run), pathlib.Path(a.large_csv) if a.large_csv else None, write=not a.no_write)
    print(f"rows={res['n_rows']} complete={res['complete']} missing_C={res['missing_C_slots']} "
          f"verdicts={'computed' if res['verdicts'] else 'not_computed'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
