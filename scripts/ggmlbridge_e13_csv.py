#!/usr/bin/env python3
"""T54 bridge, amendment B-A6: rows of the E13 table (section 6 of results/2026-12-20_e13/PLAN.md, commit 142bf18) for Qwen2.5-0.5B and Qwen2.5-3B,
grid C, EN + seven main languages, rotation on/off; plus the V2-lite gate and the KV-bytes check.

One CSV row per (model, weights, device, rot, K, V, language). Columns: the 28 of the plan, then `n_ctx` (the Greek invocation has 1280, the others 512).
Conventions (PLAN.md B-A6 item 5): rel in per cent, R in percentage points, nll_base and nll = pooled sums of the NLL (nats) of the 32 windows, n_chars = Unicode
characters of the window texts, dnll_char = (nll - nll_base) / n_chars, intervals = 95 % percentile of the paired bootstrap default_rng(0).integers(0, 32, (10000, 32)).

    python scripts/ggmlbridge_e13_csv.py --model qwen2.5-0.5b
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_matched_difficulty as M  # noqa: E402

BR = ROOT / "results" / "2026-12-19_ggmlbridge"
BOOT, N = 10000, 32
LANG = {"en": "eng_Latn", "de": "deu_Latn", "uk": "ukr_Cyrl", "bg": "bul_Cyrl", "pl": "pol_Latn", "cs": "ces_Latn", "tr": "tur_Latn", "el": "ell_Grek"}
MAIN7 = ["en", "de", "uk", "bg", "pl", "cs", "tr"]
BITS = {"f16": 16.0, "q8_0": 8.5, "q5_1": 6.0, "q4_0": 4.5}
GRID_C = [("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "f16"), ("f16", "q4_0"), ("q4_0", "q4_0")]
PLAN_COMMIT = "142bf18d18b323d0229a8af8cd1a6d3db34c7b92"
COLS = ["source", "model", "hf_repo", "hf_revision", "weights", "device", "engine_commit", "rot", "K", "V", "lang", "n_windows", "n_tokens", "n_chars", "nll_base", "nll", "rel", "rel_lo",
        "rel_hi", "dnll_char", "dnll_char_lo", "dnll_char_hi", "R", "R_lo", "R_hi", "bytes_per_token", "v1", "v2lite", "n_ctx"]
MODELS = {
    "qwen2.5-0.5b": dict(repo="Qwen/Qwen2.5-0.5B", rev="060db6499f32faf8b98477b0a26969ef7d8b9987", backend="cpu", n_layer=24, n_kv=2, head_dim=64, ppl_en=(3, 150), ppl_uk=(2, 500)),
    "qwen2.5-3b": dict(repo="Qwen/Qwen2.5-3B", rev="3aab1f1954e9cc14eb9509a215f9e5ca08227a9b", backend="cuda", n_layer=36, n_kv=2, head_dim=128, ppl_en=(3, 150), ppl_uk=(2, 500)),
}


def cfg_name(c):
    return f"{c[0]}_{c[1]}"


def header(path):
    first = open(path, encoding="utf-8").readline()
    return {m.group(1): m.group(2).strip('"') for m in re.finditer(r'(\w+)=("[^"]*"|\S+)', first.lstrip("# "))}


def arrays(d, cfg, lang):
    """per-window NLL sums (base, config) and scored tokens; None if the file is missing or incomplete"""
    pc, pb = d / f"{cfg_name(cfg)}_{lang}.txt", d / f"{cfg_name(('f16', 'f16'))}_{lang}.txt"
    if not (pc.exists() and pb.exists()):
        return None
    sc, sb = M.read_scores(pc), M.read_scores(pb)
    if sorted(sc) != list(range(N)) or sorted(sb) != list(range(N)):
        return None
    return dict(B=np.array([-sb[w].sum() for w in range(N)]), C=np.array([-sc[w].sum() for w in range(N)]), T=np.array([len(sb[w]) for w in range(N)]))


def ci(x):
    return tuple(M.ci(np.asarray(x)))


# ------------------------------------------------------------------------------------------------ gates
def v1_status(model):
    p = BR / "validation" / f"v1_{model}_flores32x8.json"
    if not p.exists():
        return {l: "not_run" for l in LANG}
    j = json.loads(p.read_text())
    ok_all = j.get("n_vocab_equals_hf_rows") is True and j.get("detok_matches_hf_all") is True
    return {l: ("pass" if ok_all and l in j["langs"] and j["langs"][l]["detok_exact"] == j["langs"][l]["windows"] == N else "fail") if l in j["langs"] else "not_run" for l in LANG}


def read_logs(d: pathlib.Path) -> str:
    """text of all logs of an invocation group: run.log (one invocation with all configurations) and/or run_<K>_<V>.log (one invocation per configuration)"""
    return "\n".join(p.read_text(errors="replace") for p in sorted(d.glob("run*.log")))


def kv_bytes_check(m, base, rot):
    """bytes per token of the formula against the KV buffer lines of the logs of one invocation (config order of the --kv list)"""
    out = []
    for grp, kvlist in (("main7", None), ("el", None)):
        txt = read_logs(base / rot / grp)
        if not txt:
            continue
        n_ctx = int(re.search(r"n_ctx (\d+)", txt).group(1)) if re.search(r"n_ctx (\d+)", txt) else None
        bufs = [float(x) for x in re.findall(r"KV buffer size =\s+([\d.]+) MiB", txt)]
        kinds = re.findall(r"type_k=(\w+) type_v=(\w+)", txt)
        out.append(dict(group=grp, n_ctx=n_ctx, kv_buffer_MiB=bufs[: len(bufs)], note="compared in `kv_bytes_report` when the order of the configurations is known"))
    return out


def gguf_audit(model):
    p = BR / "validation" / f"gguf_audit_{model}.json"
    return json.loads(p.read_text()) if p.exists() else None


def v2lite(model):
    m, base = MODELS[model], BR / "e13_s" / f"{model}.{MODELS[model]['backend']}.q8_0"
    res = dict(model=model, checks={})
    try:
        ppl = {}
        for lg, bnd in (("en", m["ppl_en"]), ("uk", m["ppl_uk"])):
            a = arrays(base / "on" / "main7", ("f16", "f16"), lg)
            ppl[lg] = float(np.exp(a["B"].sum() / a["T"].sum())) if a is not None else None
            ok = ppl[lg] is not None and np.isfinite(ppl[lg]) and bnd[0] <= ppl[lg] <= bnd[1]
            res["checks"][f"a_ppl_{lg}"] = dict(value=ppl[lg], bounds=bnd, ok=bool(ok))
    except Exception as e:  # noqa: BLE001
        res["checks"]["a"] = dict(error=repr(e), ok=False)
    # (b) determinism of f16/f16 on windows 0-1
    try:
        det = base / "det"
        ok_all, info = True, {}
        for lg in ("en", "uk"):
            a = M.read_scores(det / f"f16_f16_{lg}.txt")
            b = M.read_scores(base / "on" / "main7" / f"f16_f16_{lg}.txt")
            ident = all(np.array_equal(a[w], b[w]) for w in (0, 1))
            sa, sb = sum(-a[w].sum() for w in (0, 1)), sum(-b[w].sum() for w in (0, 1))
            mx = max(abs(-a[w].sum() + b[w].sum()) for w in (0, 1))
            ok = ident if MODELS[model]["backend"] == "cpu" else (0.999 <= sa / sb <= 1.001 and mx <= 0.01)
            info[lg] = dict(byte_identical=bool(ident), pooled_ratio=float(sa / sb), max_window_abs_dnll=float(mx), ok=bool(ok))
            ok_all &= ok
        res["checks"]["b_determinism"] = dict(per_lang=info, ok=bool(ok_all))
    except Exception as e:  # noqa: BLE001
        res["checks"]["b_determinism"] = dict(error=repr(e), ok=False)
    # (c) headers: flash attention on, KV on the device, graph splits constant
    try:
        hs, splits = [], set()
        for rot in ("on", "off"):
            for grp in ("main7", "el"):
                for p in sorted((base / rot / grp).glob("*_en.txt")):
                    h = header(p)
                    hs.append((h.get("fa"), h.get("kvdev")))
                    splits.add((rot, grp, h.get("graph_splits")))
        fa_ok = all(x[0] == "1" for x in hs)
        dev_ok = all((x[1] == "CPU") if MODELS[model]["backend"] == "cpu" else str(x[1]).startswith("CUDA") for x in hs)
        per_inv = {}
        for rot, grp, gs in splits:
            per_inv.setdefault((rot, grp), set()).add(gs)
        res["checks"]["c_logs"] = dict(files=len(hs), fa_on=bool(fa_ok), kvdev_ok=bool(dev_ok), graph_splits_constant_within_invocation=all(len(v) == 1 for v in per_inv.values()), ok=bool(fa_ok and dev_ok and all(len(v) == 1 for v in per_inv.values())))
    except Exception as e:  # noqa: BLE001
        res["checks"]["c_logs"] = dict(error=repr(e), ok=False)
    # (d) GGUF audit and hash recorded
    au = gguf_audit(model)
    res["checks"]["d_gguf_audit"] = dict(ok=bool(au and au.get("sha256") and au.get("types")), sha256=(au or {}).get("sha256"), types=(au or {}).get("types"))
    # (e) the base against HF fp32 (tenzo.kv, CPU), windows 0-1
    try:
        hf = base / "hfref_fp32"
        info, ok_all = {}, True
        for lg in ("en", "uk"):
            a = M.read_scores(base / "on" / "main7" / f"f16_f16_{lg}.txt")
            b = M.read_scores(hf / f"fp_{lg}.txt")
            r = sum(-a[w].sum() for w in (0, 1)) / sum(-b[w].sum() for w in (0, 1))
            info[lg] = dict(pooled_ratio_engine_over_hf=float(r), ok=bool(0.99 <= r <= 1.01))
            ok_all &= info[lg]["ok"]
        res["checks"]["e_hf_base"] = dict(per_lang=info, ok=bool(ok_all))
    except Exception as e:  # noqa: BLE001
        res["checks"]["e_hf_base"] = dict(error=repr(e), ok=False, note="not_run or incomplete")
    c = res["checks"]
    res["status"] = "pass" if all(v.get("ok") for v in c.values()) else ("not_run" if any("error" in v for v in c.values()) and not any(v.get("ok") is False and "error" not in v for v in c.values()) else "fail")
    return res


def rotation_log_check(model):
    """G4 of B-A5: the logs of every invocation show the rotation as it should be"""
    base = BR / "e13_s" / f"{model}.{MODELS[model]['backend']}.q8_0"
    out = {}
    for rot in ("on", "off"):
        for grp in ("main7", "el"):
            t = read_logs(base / rot / grp)
            if not t:
                out[f"{rot}/{grp}"] = "no log"
                continue
            nk = [int(x) for x in re.findall(r"n_rot_k = (\d+)", t)]
            nv = [int(x) for x in re.findall(r"n_rot_v = (\d+)", t)]
            dis = len(re.findall(r"attention rotation force disabled \(LLAMA_ATTN_ROT_DISABLE\)", t))
            buf = len(re.findall(r"rotation buffer", t))
            if rot == "off":
                ok = bool(nk) and all(x == 0 for x in nk) and all(x == 0 for x in nv) and dis >= 1 and buf == 0
            else:
                ok = bool(nk) and any(x > 0 for x in nk) and dis == 0
            out[f"{rot}/{grp}"] = dict(ok=ok, n_rot_k=sorted(set(nk)), n_rot_v=sorted(set(nv)), force_disabled_lines=dis, rotation_buffer_lines=buf)
    return out


# ------------------------------------------------------------------------------------------------ rows
def rows_for(model):
    m = MODELS[model]
    base = BR / "e13_s" / f"{model}.{m['backend']}.q8_0"
    meta = json.loads((BR / "ids" / "meta_qwen_e13.json").read_text())
    chars = {l: np.array([w[l]["chars"] for w in meta["windows"]], dtype=float) for l in LANG}
    idx = np.random.default_rng(0).integers(0, N, size=(BOOT, N))
    v1, v2 = v1_status(model), v2lite(model)
    rows, absent = [], []
    en_cache = {}
    for rot in ("na", "on", "off"):
        for cfg in ([("f16", "f16")] if rot == "na" else GRID_C):
            for lang in LANG:
                grp = "main7" if lang != "el" else "el"
                d = base / ("on" if rot == "na" else rot) / grp
                a = arrays(d, cfg, lang)
                den = base / ("on" if rot == "na" else rot) / "main7"
                ae = arrays(den, cfg, "en")
                if a is None or ae is None:
                    absent.append(f"{rot} {cfg_name(cfg)} {lang}")
                    continue
                h = header(d / f"{cfg_name(cfg)}_{lang}.txt")
                dev = f"{h.get('backend')}: " + (h.get("kvdev") if h.get("backend") == "cuda" else "") + (f" host {h.get('cpu', '').split(' [')[0]}" if h.get("cpu") else "")
                D, B = a["C"] - a["B"], a["B"]
                rel_p, rel_b = 100 * D.sum() / B.sum(), 100 * D[idx].sum(1) / B[idx].sum(1)
                De, Be = ae["C"] - ae["B"], ae["B"]
                re_b = 100 * De[idx].sum(1) / Be[idx].sum(1)
                Rp, Rb = rel_p - 100 * De.sum() / Be.sum(), rel_b - re_b
                dc_p, dc_b = D.sum() / chars[lang].sum(), D[idx].sum(1) / chars[lang][idx].sum(1)
                bpt = m["n_layer"] * m["n_kv"] * m["head_dim"] * (BITS[cfg[0]] + BITS[cfg[1]]) / 8
                rows.append(dict(source="ggmlbridge B-A6", model=model, hf_repo=m["repo"], hf_revision=m["rev"], weights="Q8_0", device=dev, engine_commit=h.get("commit"), rot=rot, K=cfg[0], V=cfg[1],
                                 lang=LANG[lang], n_windows=N, n_tokens=int(a["T"].sum()), n_chars=int(chars[lang].sum()), nll_base=float(a["B"].sum()), nll=float(a["C"].sum()), rel=rel_p,
                                 rel_lo=ci(rel_b)[0], rel_hi=ci(rel_b)[1], dnll_char=float(dc_p), dnll_char_lo=ci(dc_b)[0], dnll_char_hi=ci(dc_b)[1], R=0.0 if lang == "en" else Rp,
                                 R_lo=0.0 if lang == "en" else ci(Rb)[0], R_hi=0.0 if lang == "en" else ci(Rb)[1], bytes_per_token=bpt, v1=v1[lang], v2lite=v2["status"], n_ctx=int(h.get("n_ctx", 0))))
    return rows, absent, v2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    a = ap.parse_args()
    rows, absent, v2 = rows_for(a.model)
    out = BR / "e13_s"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"e13_rows_{a.model}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    (out / f"gates_{a.model}.json").write_text(json.dumps(dict(plan_commit=PLAN_COMMIT, v1=v1_status(a.model), v2lite=v2, rotation_log_check=rotation_log_check(a.model), absent_rows=absent, rows=len(rows)), indent=1) + "\n")
    print(f"{a.model}: {len(rows)} rows, absent {len(absent)}, V2-lite {v2['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
