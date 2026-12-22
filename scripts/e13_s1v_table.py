#!/usr/bin/env python3
"""E13 S1-V (amendment A4) table: NTREX-128 rows in the section-6 format (+ n_ctx), separate from FLORES.

Reads the committed NTREX ids/configs (results/2026-12-20_e13/s1v), the ingested S1-V kernel outputs
(results/2026-12-20_e13_gpu/s1v), and the FLORES V2-lite status per model (results/2026-12-20_e13_gpu/validation).
Writes results/2026-12-20_e13_gpu/s1v/table_e13_s1v.csv and gates_summary.json.

Policy: V1 is checked per (model, language) on the NTREX ids/texts. A failure in any of the 8 main languages
fails the whole model gate here (conservative, fail-closed); PLAN section 3 is pair-level, so a partial model
could later be admitted by relaxing this to per-language rows. V2-lite is the FLORES model-level status per the
frozen verdict_rule_notes@54e536c, and the s1v-reconverted GGUF sha256/tensor signature must equal the
FLORES-phase one (A3.2 artifact identity of the inherited status).

    python scripts/e13_s1v_table.py [--run results/2026-12-20_e13_gpu]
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
import e13_survey_table as T  # noqa: E402

LANG_ORDER = ["eng", "deu", "ukr", "bul", "pol", "ces", "tur", "ell"]
FULL_BY_SHORT = {"eng": "eng_Latn", "deu": "deu_Latn", "ukr": "ukr_Cyrl", "bul": "bul_Cyrl",
                 "pol": "pol_Latn", "ces": "ces_Latn", "tur": "tur_Latn", "ell": "ell_Grek"}


def v1_gate_ntrex(run: pathlib.Path, model: str) -> dict:
    p = run / "validation" / f"v1_{model}_ntrex.json"
    if not p.exists():
        return {s: False for s in LANG_ORDER}
    j = json.loads(p.read_text(encoding="utf-8"))
    vocab_ok = bool(j.get("n_vocab_equals_hf_rows", False))
    out = {}
    for short in LANG_ORDER:
        lr = j.get("langs", {}).get(short, {})
        det_ok = any(lr.get(k) == 32 for k in ("detok_raw_exact", "detok_raw_equal_after_one_leading_space",
                                               "detok_exact", "detok_equal_after_one_leading_space"))
        out[short] = bool(vocab_ok and lr.get("windows") == 32 and lr.get("ids_file_equals_hf_encode") == 32 and det_ok)
    return out


def check_logs(base_dir: pathlib.Path, configs: list[dict], buckets: list[int]) -> tuple[bool, dict]:
    """Independent checks of the trimmed raw logs: FA, CUDA KV, constant graph_splits, per-block rotation."""
    problems = []
    logs = sorted((base_dir / "logs").glob("s1v_*.log"))
    splits = set()
    n_blocks = 0
    marker = re.compile(
        r"\[llamacpp_score\] (\w+)/(\w+) graph_splits=(-?\d+) kv_buffer=(\S+) "
        r"n_rot_k=(-?\d+) n_rot_v=(-?\d+) rot_disabled=(\d+)")
    want_on = [(c["K"], c["V"]) for c in configs if c["rot"] == "on"]
    want_off = [(c["K"], c["V"]) for c in configs if c["rot"] == "off"] + [("f16", "f16")]
    expected_names = set()
    for nc in buckets:
        expected_names.add(f"s1v_na_{nc}.log")
        expected_names.add(f"s1v_off_{nc}.log")
        if want_on:
            expected_names.add(f"s1v_on_{nc}.log")
    got_names = {p.name for p in logs}
    if got_names != expected_names:
        problems.append(f"log set differs: missing {sorted(expected_names - got_names)}, extra {sorted(got_names - expected_names)}")
    for p in logs:
        m_mode = re.match(r"s1v_(na|on|off)_(\d+)\.log$", p.name)
        if not m_mode:
            problems.append(f"unexpected log name {p.name}")
            continue
        mode = m_mode.group(1)
        txt = p.read_text(errors="replace")
        parts = re.split(r"(?m)^(?=llama_context: n_ctx\s+=)", txt)
        block_pairs = []
        for part in parts:
            mm = marker.search(part)
            if not mm:
                continue
            n_blocks += 1
            k, v = mm.group(1), mm.group(2)
            block_pairs.append((k, v))
            gs = int(mm.group(3))
            splits.add(gs)
            mark_k, mark_v, mark_dis = int(mm.group(5)), int(mm.group(6)), int(mm.group(7))
            nks = sorted({int(x) for x in re.findall(r"llama_kv_cache:\s*n_rot_k\s*=\s*(\d+)", part)})
            nvs = sorted({int(x) for x in re.findall(r"llama_kv_cache:\s*n_rot_v\s*=\s*(\d+)", part)})
            force = "attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)" in part
            if not re.search(r"flash_attn\s*=\s*enabled", part):
                problems.append(f"{p.name} {k}/{v}: flash_attn not enabled")
            if any(not x.startswith("CUDA") for x in mm.group(4).split(",")):
                problems.append(f"{p.name} {k}/{v}: KV buffer not on CUDA: {mm.group(4)}")
            if len(nks) != 1 or len(nvs) != 1:
                problems.append(f"{p.name} {k}/{v}: missing/duplicate n_rot lines {nks} {nvs}")
                continue
            if mark_k != nks[0] or mark_v != nvs[0]:
                problems.append(f"{p.name} {k}/{v}: marker n_rot mismatch")
            if mode == "na":
                if (k, v) != ("f16", "f16") or force or mark_dis != 0 or nks != [0] or nvs != [0]:
                    problems.append(f"{p.name} {k}/{v}: bad na block")
            elif mode == "off":
                if not force or mark_dis != 1 or nks != [0] or nvs != [0]:
                    problems.append(f"{p.name} {k}/{v}: bad off block")
            elif mode == "on":
                if force or mark_dis != 0:
                    problems.append(f"{p.name} {k}/{v}: force disabled in on log")
                want_k = 0 if k == "f16" else 1
                want_v = 0 if v == "f16" else 1
                if (nks[0] > 0) != bool(want_k) or (nvs[0] > 0) != bool(want_v):
                    problems.append(f"{p.name} {k}/{v}: on n_rot {nks} {nvs} disagree with types")
        want_pairs = [("f16", "f16")] if mode == "na" else (want_on if mode == "on" else want_off)
        if block_pairs != want_pairs:
            problems.append(f"{p.name}: pairs {block_pairs} != expected {want_pairs}")
    info = dict(n_logs=len(logs), n_blocks=n_blocks, graph_splits=sorted(splits), problems=problems[:8])
    if not logs:
        problems.append("no s1v logs")
    if len(splits) != 1:
        problems.append(f"graph_splits not constant: {sorted(splits)}")
    return bool(logs and n_blocks and len(splits) == 1 and not problems), info


def check_det(base_dir: pathlib.Path, base_lang: str = "eng") -> dict:
    out = {}
    ok = True
    for short in ("eng", "ukr"):
        p_det = base_dir / "det" / f"f16_f16_{short}.txt"
        p_base = base_dir / "na" / f"f16_f16_{short}.txt"
        try:
            a = T.read_scores(p_det, n=2)
            b = T.read_scores(p_base)
            ws = [0, 1]
            na = sum(-a[w][1] for w in ws)
            nb = sum(-b[w][1] for w in ws)
            ratio = na / nb
            max_dnll = max(abs((-a[w][1]) - (-b[w][1])) for w in ws)
            good = bool(0.999 <= ratio <= 1.001 and max_dnll <= 0.01)
            out[short] = dict(pooled_ratio=ratio, max_abs_window_dNLL=max_dnll, ok=good)
            ok = ok and good
        except Exception as e:  # noqa: BLE001
            out[short] = dict(error=repr(e), ok=False)
            ok = False
    return dict(ok=ok, langs=out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=str(ROOT / "results" / "2026-12-20_e13_gpu"))
    a = ap.parse_args()
    run_all = pathlib.Path(a.run)
    s1v_run = run_all / "s1v"
    ids_meta = json.loads((ROOT / "results" / "2026-12-20_e13" / "s1v" / "meta.json").read_text(encoding="utf-8"))
    configs_json = json.loads((ROOT / "results" / "2026-12-20_e13" / "s1v" / "configs.json").read_text(encoding="utf-8"))
    meta = T.load_meta(s1v_run)
    flores_meta = T.load_meta(run_all)
    idx = np.random.default_rng(0).integers(0, T.NW, size=(T.BOOT, T.NW))
    rows = []
    gates = {}
    for model in T.SET_G:
        base_dir = s1v_run / "scores" / f"{model}.cuda.q8_0"
        if not base_dir.exists():
            continue
        mi_raw = T.model_info(meta, model)
        wr = mi_raw.get("weights", {}).get("Q8_0", {}) if isinstance(mi_raw.get("weights"), dict) else {}
        audit_s1v = wr.get("audit") or mi_raw.get("audit") or {}
        mi = dict(hf_repo=mi_raw.get("hf_repo"), hf_revision=mi_raw.get("hf_revision"),
                  gguf_sha256=wr.get("gguf_sha256") or mi_raw.get("gguf_sha256"), audit=audit_s1v)
        # A3.2 artifact identity of the inherited FLORES V2-lite status: same GGUF bytes and tensor signature
        try:
            fl_raw = T.model_info(flores_meta, model)
            fl_wr = fl_raw.get("weights", {}).get("Q8_0", {}) if isinstance(fl_raw.get("weights"), dict) else {}
            fl_sha = fl_wr.get("gguf_sha256") or fl_raw.get("gguf_sha256")
            fl_sig = (fl_wr.get("audit") or fl_raw.get("audit") or {}).get("tensor_signature_sha256")
        except SystemExit:
            fl_sha, fl_sig = None, None
        s1v_sig = (audit_s1v or {}).get("tensor_signature_sha256")
        gguf_identity_ok = bool(mi["gguf_sha256"] and fl_sha and mi["gguf_sha256"] == fl_sha
                                and s1v_sig and fl_sig and s1v_sig == fl_sig)
        # V1 on NTREX ids/texts
        v1 = v1_gate_ntrex(s1v_run, model)
        # V2-lite is the model-level status from the FLORES phase (A4)
        v2_status = None
        v2p = run_all / "validation" / f"v2lite_{model}.json"
        if v2p.exists():
            v2_status = json.loads(v2p.read_text(encoding="utf-8")).get("status")
        # config list (committed before the NTREX run)
        configs = configs_json["models"][model]["configs"]
        cfg_tuples = [(c["K"], c["V"], c["rot"]) for c in configs]
        problems = []
        # every expected score file exists, no unexpected config/lang; headers verified
        got = set()
        header_bad = []
        s1v_lang_info = ids_meta["models"][model]
        per_lang = ids_meta["groups"][s1v_lang_info["group"]]["variants"][s1v_lang_info["bos_variant"]]["per_lang"]
        for short in LANG_ORDER:
            n_ctx_expected = int(ids_meta["models"][model]["n_ctx"][FULL_BY_SHORT[short]])
            for k, v, rot in cfg_tuples:
                fname = f"{k}_{v}_{short}.txt"
                p = base_dir / ("na" if rot == "na" else rot) / fname
                if not p.exists():
                    problems.append(f"missing score {p}")
                    continue
                got.add((k, v, rot, short))
                h = T.header(p)
                if (h.get("commit") != T.COMMIT or h.get("backend") != "cuda" or h.get("wtype", "").lower() != "q8_0"
                        or h.get("fa") != "1" or not str(h.get("kvdev", "")).startswith("CUDA")):
                    header_bad.append(str(p))
                if h.get("lang") != short or h.get("type_k") != k or h.get("type_v") != v:
                    header_bad.append(f"{p}: header identity {h}")
                if int(h.get("n_ctx", 0)) != n_ctx_expected:
                    header_bad.append(f"{p}: n_ctx {h.get('n_ctx')} != {n_ctx_expected}")
                if int(h.get("rot_disabled", -1)) != (1 if rot == "off" else 0):
                    header_bad.append(f"{p}: rot_disabled {h.get('rot_disabled')} for rot {rot}")
                if rot == "na":
                    if h.get("rot") != "na":
                        header_bad.append(f"{p}: expected rot=na, got {h.get('rot')}")
                elif rot == "on":
                    if h.get("rot") != "on":
                        header_bad.append(f"{p}: expected rot=on, got {h.get('rot')}")
                    if (k != "f16" and int(h.get("n_rot_k", 0)) <= 0) or (v != "f16" and int(h.get("n_rot_v", 0)) <= 0):
                        header_bad.append(f"{p}: rot on n_rot not positive for quant types")
                elif rot == "off":
                    if h.get("rot") != "off" or h.get("n_rot_k") != "0" or h.get("n_rot_v") != "0":
                        header_bad.append(f"{p}: expected rot=off with n_rot=0")
        if header_bad:
            problems.extend(header_bad[:6])
        # f16/f16 on == off byte identity per language (off copy is an internal gate, not a row)
        ident = {}
        for short in LANG_ORDER:
            a_p = base_dir / "na" / f"f16_f16_{short}.txt"
            b_p = base_dir / "off" / f"f16_f16_{short}.txt"
            if not (a_p.exists() and b_p.exists()):
                ident[short] = False
                continue
            a_lines = [l for l in open(a_p, encoding="utf-8") if l.startswith(("w ", "lp "))]
            b_lines = [l for l in open(b_p, encoding="utf-8") if l.startswith(("w ", "lp "))]
            ident[short] = bool(a_lines == b_lines)
        identity_ok = bool(ident) and all(ident.values())
        if not identity_ok:
            problems.append(f"f16/f16 on != off: {[k for k, v in ident.items() if not v]}")
        buckets = sorted({int(per_lang[FULL_BY_SHORT[s]]["n_ctx"]) for s in LANG_ORDER})
        logs_ok, log_info = check_logs(base_dir, configs, buckets)
        if not logs_ok:
            problems.extend(log_info.get("problems") or ["log check failed"])
        det = check_det(base_dir)
        if not det["ok"]:
            problems.append("determinism check failed")
        v1_ok = all(v1.get(s, False) for s in LANG_ORDER)
        if not v1_ok:
            problems.append(f"V1 failed: {[s for s in LANG_ORDER if not v1.get(s)]}")
        v2_ok = v2_status in ("pass", "pass_inherited")
        if not v2_ok:
            problems.append(f"V2-lite FLORES status not pass: {v2_status}")
        if not gguf_identity_ok:
            problems.append(f"GGUF identity vs FLORES differs: sha {mi['gguf_sha256']} vs {fl_sha}, "
                            f"sig {s1v_sig} vs {fl_sig}")
        passed = bool(not problems and v1_ok and v2_ok and gguf_identity_ok)
        gates[model] = dict(v1=v1, v2lite=v2_status, gguf_identity=dict(
            ok=gguf_identity_ok, s1v_sha256=mi["gguf_sha256"], flores_sha256=fl_sha,
            s1v_tensor_signature=s1v_sig, flores_tensor_signature=fl_sig),
            logs=log_info, f16_identity=ident, det=det, passed=passed, problems=problems[:10])
        if not passed:
            continue

        # EN relative-loss cache per (rot, K, V), relative to the na f16/f16 EN base
        en_base_sc = T.read_scores(base_dir / "na" / "f16_f16_eng.txt")
        B_e = np.array([en_base_sc[w][1] for w in range(T.NW)], dtype=float)
        en_boot = {}
        en_pt_cache = {}
        for k, v, rot in cfg_tuples:
            ep = base_dir / ("na" if rot == "na" else rot) / f"{T.cfg_name(k, v)}_eng.txt"
            sc = T.read_scores(ep)
            C_e = B_e if (k, v) == ("f16", "f16") and rot == "na" else np.array([sc[w][1] for w in range(T.NW)], dtype=float)
            D_e = C_e - B_e
            en_pt = 100.0 * D_e.sum() / B_e.sum()
            en_boot[(rot, k, v)] = (en_pt, 100.0 * D_e[idx].sum(axis=1) / B_e[idx].sum(axis=1))
            en_pt_cache[(rot, k, v)] = en_pt
        m = T.MODELS[model]
        for short in LANG_ORDER:
            full = FULL_BY_SHORT[short]
            base_p = base_dir / "na" / f"f16_f16_{short}.txt"
            base_sc = T.read_scores(base_p)
            B = np.array([base_sc[w][1] for w in range(T.NW)], dtype=float)
            Tk = np.array([base_sc[w][0] for w in range(T.NW)], dtype=float)
            chars = np.asarray(per_lang[full]["window_chars"], dtype=float)
            assert len(chars) == T.NW
            n_chars = int(chars.sum())
            n_tokens = int(Tk.sum())
            n_ctx = int(per_lang[full]["n_ctx"])
            for k, v, rot in cfg_tuples:
                if rot == "na":
                    C = B
                else:
                    sc = T.read_scores(base_dir / rot / f"{T.cfg_name(k, v)}_{short}.txt")
                    if any(sc[w][0] != base_sc[w][0] for w in range(T.NW)):
                        raise ValueError(f"token counts differ between base and {k}/{v} for {model}/{short}")
                    C = np.array([sc[w][1] for w in range(T.NW)], dtype=float)
                D = C - B
                nll_base, nll = float(B.sum()), float(C.sum())
                rel_pt = 100.0 * D.sum() / B.sum()
                rel_boot = 100.0 * D[idx].sum(axis=1) / B[idx].sum(axis=1)
                rel_lo, rel_hi = T.ci(rel_boot)
                dc_pt = D.sum() / n_chars
                dc_boot = D[idx].sum(axis=1) / chars[idx].sum(axis=1)
                dc_lo, dc_hi = T.ci(dc_boot)
                if short == "eng":
                    R_pt, R_lo, R_hi = 0.0, 0.0, 0.0
                else:
                    en_pt, en_b = en_boot[(rot, k, v)]
                    R_pt = rel_pt - en_pt
                    R_lo, R_hi = T.ci(rel_boot - en_b)
                bpt = m["n_layer"] * m["n_kv"] * m["hd"] * (T.BITS[k] + T.BITS[v]) / 8.0
                rows.append(dict(
                    source="e13_s1v", model=model, hf_repo=mi["hf_repo"], hf_revision=mi["hf_revision"],
                    weights="Q8_0", device="cuda: CUDA0", engine_commit=T.COMMIT,
                    rot=rot, K=k, V=v, lang=short,
                    n_windows=T.NW, n_tokens=n_tokens, n_chars=n_chars, nll_base=nll_base, nll=nll,
                    rel=rel_pt, rel_lo=rel_lo, rel_hi=rel_hi, dnll_char=dc_pt, dnll_char_lo=dc_lo,
                    dnll_char_hi=dc_hi, R=R_pt, R_lo=R_lo, R_hi=R_hi, bytes_per_token=bpt,
                    v1="pass", v2lite=v2_status, n_ctx=n_ctx,
                ))

    seen = set()
    for r in rows:
        key = (r["model"], r["weights"], r["device"], r["rot"], r["K"], r["V"], r["lang"])
        if key in seen:
            raise SystemExit(f"duplicate row {key}")
        seen.add(key)
    order = {m: i for i, m in enumerate(T.SET_G)}
    rows.sort(key=lambda r: (order.get(r["model"], 999), LANG_ORDER.index(r["lang"]),
                             {"na": 0, "on": 1, "off": 2}[r["rot"]], T.TYPES.index(r["K"]), T.TYPES.index(r["V"])))
    out_csv = s1v_run / "table_e13_s1v.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=T.FIELDS)
        w.writeheader()
        w.writerows(rows)
    (s1v_run / "gates_summary.json").write_text(json.dumps(gates, indent=1) + "\n", encoding="utf-8")
    print(f"table_e13_s1v: {len(rows)} rows, {len(gates)} models; gates: "
          + ", ".join(f"{m}:{'pass' if g['passed'] else 'fail'}" for m, g in gates.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
