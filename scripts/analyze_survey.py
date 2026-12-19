#!/usr/bin/env python3
"""Verdicts P12a-P12f of results/2026-12-19_survey/PLAN.md from score files, plus table_survey.csv.

Exact 36-column CSV schema of table_realkv.csv so survey and realkv CSVs merge directly for E11.
Bootstrap: pooled over windows, 10 000 paired window-index resamples, seed 0 fresh per corpus, 95% percentile CI.
"""
from __future__ import annotations

import csv
import json
import os
import pathlib
import re
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_matched_difficulty as M  # noqa: E402

RUN = pathlib.Path(os.environ.get("SURVEY_RUN_DIR", ROOT / "results/2026-12-19_survey"))
BOOT = 10000
BASE = ("f16", "f16")
GRID = [
    ("f16", "f16"), ("q8_0", "q8_0"), ("q4_0", "q4_0"), ("q4_0", "f16"),
    ("f16", "q4_0"), ("q4_0", "q8_0"), ("q8_0", "q4_0"),
]
EXPLORATORY = [("q5_1", "q5_1"), ("iq4_nl", "iq4_nl")]
BITS = {"f16": 16.0, "q8_0": 8.5, "q4_0": 4.5, "q5_1": 6.0, "iq4_nl": 4.5}
CORPORA = {
    "flores32": dict(langs=("uk",), n=32),
    "flores11": dict(langs=("uk", "bg", "pl", "cs", "de"), n=48),
}
KV_ELEMS = {
    "qwen3-8b-base": 36 * 8 * 128,
    "qwen3-8b-base-nobos": 36 * 8 * 128,
    "llama-3.1-8b": 32 * 8 * 128,
    "mistral-7b-v0.3": 32 * 8 * 128,
    "olmo-2-1124-7b": 32 * 32 * 128,
    "gemma-3-12b-it": 48 * 8 * 256,
    "mamaylm-gemma-3-12b-it-v1.0": 48 * 8 * 256,
    "lapa-v0.1.2-instruct": 48 * 8 * 256,
    "lapa-12b-pt": 48 * 8 * 256,
    "eurollm-9b-instruct": 42 * 8 * 128,
    "spectra-trilm-1.5b": 24 * 32 * 64,
    "spectra-floatlm-1.5b": 24 * 32 * 64,
    "spectra-trilm-2.4b": 30 * 36 * 64,
    "spectra-floatlm-2.4b": 30 * 36 * 64,
}
ARCH_CLASS = {
    "qwen3-8b-base": "qk_norm",
    "qwen3-8b-base-nobos": "qk_norm",
    "olmo-2-1124-7b": "qk_norm",
    "gemma-3-12b-it": "qk_norm",
    "mamaylm-gemma-3-12b-it-v1.0": "qk_norm",
    "lapa-v0.1.2-instruct": "qk_norm",
    "lapa-12b-pt": "qk_norm",
    "llama-3.1-8b": "no_bias_no_qknorm",
    "mistral-7b-v0.3": "no_bias_no_qknorm",
    "eurollm-9b-instruct": "no_bias_no_qknorm",
    "spectra-trilm-1.5b": "ternary",
    "spectra-floatlm-1.5b": "no_bias_no_qknorm",
    "spectra-trilm-2.4b": "ternary",
    "spectra-floatlm-2.4b": "no_bias_no_qknorm",
}
QK_NORM_MODELS = {m for m, a in ARCH_CLASS.items() if a == "qk_norm"}
NO_BIAS_NO_QKNORM_MODELS = ("llama-3.1-8b", "mistral-7b-v0.3", "eurollm-9b-instruct")
SPECTRA_PAIRS = [
    dict(name="spectra_1.5b_cuda_q8", trilm=("spectra-trilm-1.5b", "cuda", "q8_0"), floatlm=("spectra-floatlm-1.5b", "cuda", "q8_0")),
    dict(name="spectra_2.4b_cuda_q8", trilm=("spectra-trilm-2.4b", "cuda", "q8_0"), floatlm=("spectra-floatlm-2.4b", "cuda", "q8_0")),
    dict(name="spectra_1.5b_cpu_tq2", trilm=("spectra-trilm-1.5b", "cpu-avx2-kaggle", "tq2_0"), floatlm=("spectra-floatlm-1.5b", "cpu-avx2-kaggle", "q8_0")),
    dict(name="spectra_2.4b_cpu_tq2", trilm=("spectra-trilm-2.4b", "cpu-avx2-kaggle", "tq2_0"), floatlm=("spectra-floatlm-2.4b", "cpu-avx2-kaggle", "q8_0")),
    dict(name="spectra_1.5b_cpu_q8", trilm=("spectra-trilm-1.5b", "cpu-avx2-kaggle", "q8_0"), floatlm=("spectra-floatlm-1.5b", "cpu-avx2-kaggle", "q8_0")),
    dict(name="spectra_2.4b_cpu_q8", trilm=("spectra-trilm-2.4b", "cpu-avx2-kaggle", "q8_0"), floatlm=("spectra-floatlm-2.4b", "cpu-avx2-kaggle", "q8_0")),
]
HEADER_KEYS = ("engine", "commit", "backend", "wtype", "threads", "fa", "n_vocab", "cpu")


def cfg_name(c) -> str:
    return f"{c[0]}_{c[1]}"


def header(path) -> dict:
    first = open(path, encoding="utf-8").readline()
    out = {}
    for m in re.finditer(r'(\w+)=("[^"]*"|\S+)', first.lstrip("# ")):
        out[m.group(1)] = m.group(2).strip('"')
    return out


def ci(x):
    return M.ci(np.asarray(x))


def scores_ok(path, n) -> bool:
    return path.exists() and sorted(M.read_scores(path)) == list(range(n))


def point(st, key):
    return float(np.ravel(st["point"][key])[0])


def diff(a, b, key):
    d = a["boot"][key] - b["boot"][key]
    return dict(diff=point(a, key) - point(b, key), ci=list(ci(d)))


def is_rot_off(backend: str) -> bool:
    return (backend or "").lower().endswith("-norot")


def get_validation_status(model: str, backend: str, corpus: str, wtype: str) -> str:
    v1_path = RUN / "validation" / f"v1_{model}_{corpus}.json"
    if v1_path.exists():
        v1 = json.loads(v1_path.read_text(encoding="utf-8"))
        detok_ok = bool(v1.get("detok_raw_matches_hf_all") or v1.get("detok_matches_hf_all"))
        enc_ok = all(r.get("ids_file_equals_hf_encode") == r.get("windows") for r in v1.get("langs", {}).values())
        if not detok_ok or not enc_ok or not v1.get("n_vocab_equals_hf_rows", True):
            return "failed"
    v2_path = RUN / "validation" / f"v2lite_{model}_{backend}_{wtype.lower()}.json"
    if not v2_path.exists():
        v2_path = RUN / "validation" / f"v2lite_{model}_{wtype.lower()}.json"
    if v2_path.exists():
        v2 = json.loads(v2_path.read_text(encoding="utf-8"))
        if not v2.get("passed", False):
            return "failed"
        if is_rot_off(backend):
            lc = v2.get("log_checks", {})
            rk = lc.get("n_rot_k_vals", [])
            rv = lc.get("n_rot_v_vals", [])
            if (
                lc.get("rot_disabled_count", 0) < 5
                or len(rk) < 5
                or len(rv) < 5
                or any(x != 0 for x in rk)
                or any(x != 0 for x in rv)
            ):
                return "failed"
        return "passed" if v1_path.exists() else "not_checked"
    # Fallback override file if manually recorded
    st_path = RUN / "validation" / "v2_status.json"
    if st_path.exists():
        st = json.loads(st_path.read_text(encoding="utf-8"))
        if model in st:
            return st[model]["status"]
    return "not_checked"


class Run:
    def __init__(self, corpus: str, d: pathlib.Path, lang: str):
        self.corpus, self.dir, self.lang = corpus, d, lang
        self.key = d.name
        self.model, self.backend, self.wtype = self.key.rsplit(".", 2)
        self.n = CORPORA[corpus]["n"]
        self.langs = ("en", self.lang)

    def has(self, c) -> bool:
        return all(scores_ok(self.dir / f"{cfg_name(c)}_{lg}.txt", self.n) for lg in self.langs)

    def configs(self):
        return [c for c in GRID + EXPLORATORY if self.has(c)]

    def check_headers(self, cfgs):
        ref = None
        rot_off = is_rot_off(self.backend)
        for c in cfgs:
            for lg in self.langs:
                h = header(self.dir / f"{cfg_name(c)}_{lg}.txt")
                cur = {k: h.get(k) for k in HEADER_KEYS}
                if ref is None:
                    ref = cur
                assert cur == ref, f"{self.key}/{self.lang}: header differs inside one run: {cur} vs {ref}"
                assert (h["type_k"], h["type_v"]) == c, (self.key, c, h)
                if rot_off:
                    exp_rot = "na" if c == BASE else "off"
                    assert h.get("rot") == exp_rot, f"{self.key}/{self.lang}/{c}: expected rot={exp_rot}, got {h.get('rot')}"
                    assert h.get("n_rot_k") == "0", f"{self.key}/{self.lang}/{c}: expected n_rot_k=0, got {h.get('n_rot_k')}"
                    assert h.get("n_rot_v") == "0", f"{self.key}/{self.lang}/{c}: expected n_rot_v=0, got {h.get('n_rot_v')}"
                hb = header(self.dir / f"{cfg_name(BASE)}_{lg}.txt")
                assert h["ids_sha256"] == hb["ids_sha256"], f"{self.key}/{self.lang}: windows differ between {c} and base"
        assert ref["backend"] == self.backend and ref["wtype"].lower() == self.wtype.lower(), (self.key, ref)
        return ref

    def arrays(self, c, base_dir: pathlib.Path | None = None, base_cfg=BASE):
        bd = base_dir or self.dir
        arr = {}
        for lg in self.langs:
            base = M.read_scores(bd / f"{cfg_name(base_cfg)}_{lg}.txt")
            sch = M.read_scores(self.dir / f"{cfg_name(c)}_{lg}.txt")
            S, C, B, D, N = M.per_window(base, sch, sorted(base))
            arr[lg] = dict(S=S, C=C, B=B, D=D, N=N)
        return arr

    def stats(self, c, idx, base_dir: pathlib.Path | None = None, base_cfg=BASE):
        arr = self.arrays(c, base_dir=base_dir, base_cfg=base_cfg)
        res = {}
        for tag, ix in (("point", None), ("boot", idx)):
            st = {lg: M.stats(v, ix) for lg, v in arr.items()}
            en, lg = st["en"], st[self.lang]
            me = M.matched(en["S"], en["C"], en["C"], M.LT4)
            ml = M.matched(lg["S"], lg["C"], en["C"], M.LT4)
            rel_en, rel_l = en["D"] / en["B"], lg["D"] / lg["B"]
            res[tag] = dict(
                kappa=lg["B"] / en["B"],
                phi=lg["N"] / en["N"],
                ratio_lt4=ml / me,
                diff_lt4=ml - me,
                en_matched=me,
                rel_en_pp=100 * rel_en,
                rel_l_pp=100 * rel_l,
                R_pp=100 * (rel_l - rel_en),
            )
        res["defined"] = bool(ci(res["boot"]["en_matched"])[0] > 0)
        res["tokens"] = {lg: int(arr[lg]["N"].sum()) for lg in arr}
        return res


def rule_p12ab(st):
    val = point(st, "rel_en_pp")
    lo, hi = ci(st["boot"]["rel_en_pp"])
    if hi < 5.0:
        v = "confirmed"
    elif lo >= 5.0:
        v = "refuted"
    else:
        v = "inconclusive"
    return dict(verdict=v, rel_en_pp=val, rel_en_ci=[lo, hi])


def rule_p12c(st):
    val = point(st, "R_pp")
    lo, hi = ci(st["boot"]["R_pp"])
    if lo >= -0.2 and hi <= 0.2:
        v = "confirmed"
    elif hi < -0.2 or lo > 0.2:
        v = "refuted"
    else:
        v = "inconclusive"
    return dict(verdict=v, R_pp=val, R_ci=[lo, hi])


def rule_p12d(st):
    rel_en = point(st, "rel_en_pp")
    val = point(st, "R_pp")
    lo, hi = ci(st["boot"]["R_pp"])
    if rel_en < 1.0:
        return dict(verdict="not_applicable", rel_en_pp=rel_en, R_pp=val, R_ci=[lo, hi])
    v = "confirmed" if lo > 0 else "refuted" if hi < 0 else "inconclusive"
    return dict(verdict=v, rel_en_pp=rel_en, R_pp=val, R_ci=[lo, hi])


def table_rows(run: Run, hdr: dict, st: dict, v2_status: str):
    elems = KV_ELEMS.get(run.model)
    first = next(iter(st.values()))
    zero = dict(
        point={k: np.zeros(1) for k in ("rel_en_pp", "rel_l_pp", "R_pp")}
        | {k: first["point"][k] for k in ("kappa", "phi")}
        | {"ratio_lt4": np.full(1, np.nan)},
        boot={k: np.zeros(2) for k in ("rel_en_pp", "rel_l_pp", "R_pp")}
        | {k: first["boot"][k] for k in ("kappa", "phi")}
        | {"ratio_lt4": np.full(2, np.nan)},
        defined=False,
        tokens=first["tokens"],
    )
    for c, s in [(BASE, zero)] + list(st.items()):
        row = dict(
            corpus=run.corpus,
            language=run.lang,
            model=run.model,
            engine=hdr["engine"],
            commit=hdr["commit"][:9],
            backend=run.backend,
            wtype=run.wtype,
            threads=hdr["threads"],
            v2_status=v2_status,
            type_k=c[0],
            type_v=c[1],
            bits_k=BITS[c[0]],
            bits_v=BITS[c[1]],
            kv_bytes_per_token=None if elems is None else elems * (BITS[c[0]] + BITS[c[1]]) / 8,
            windows=run.n,
            scored_tokens_en=s["tokens"]["en"],
            scored_tokens_l=s["tokens"][run.lang],
        )
        for key in ("rel_en_pp", "rel_l_pp", "R_pp", "kappa", "phi", "ratio_lt4"):
            lo, hi = ci(s["boot"][key])
            row[key], row[key + "_lo"], row[key + "_hi"] = point(s, key), lo, hi
        row["ratio_lt4_defined"] = s["defined"]
        yield row


def main() -> int:
    report: dict = {
        "plan": "results/2026-12-19_survey/PLAN.md",
        "bootstrap": BOOT,
        "runs": {},
        "P12a": {},
        "P12a_rot_on": {},
        "P12a_rot_off": {},
        "P12b": {},
        "P12b_rot_on": {},
        "P12b_rot_off": {},
        "P12c": {},
        "P12c_rot_on": {},
        "P12c_rot_off": {},
        "P12d": {},
        "P12d_rot_on": {},
        "P12d_rot_off": {},
        "P12e": {},
        "P12f": [],
        "gemma3_triplet": [],
        "rot_on_vs_off": {},
        "stability_checks": {},
        "stability_checks_rot_on": {},
        "stability_checks_rot_off": {},
    }
    rows = []
    runs_stats = {}
    run_objs = {}
    corpus_idx = {}

    for corpus, cc in CORPORA.items():
        base_dir = RUN / "scores" / corpus
        if not base_dir.exists():
            continue
        idx = np.random.default_rng(0).integers(0, cc["n"], size=(BOOT, cc["n"]))
        corpus_idx[corpus] = idx
        for d in sorted(p for p in base_dir.iterdir() if p.is_dir()):
            for lang in cc["langs"]:
                run = Run(corpus, d, lang)
                if not run.has(BASE):
                    continue
                cfgs = run.configs()
                hdr = run.check_headers(cfgs)
                st = {c: run.stats(c, idx) for c in cfgs if c != BASE}
                if not st:
                    continue
                v2_st = get_validation_status(run.model, run.backend, corpus, run.wtype)
                rkey = f"{corpus}/{lang}/{run.key}"
                runs_stats[rkey] = st
                run_objs[rkey] = run
                rows.extend(table_rows(run, hdr, st, v2_st))
                report["runs"][rkey] = dict(
                    corpus=corpus, language=lang, model=run.model, backend=run.backend,
                    rot_mode="off" if is_rot_off(run.backend) else "on",
                    wtype=run.wtype, arch=ARCH_CLASS.get(run.model, "unknown"),
                    v2_status=v2_st, configs=[cfg_name(c) for c in cfgs],
                )

    # Evaluate P12a, P12b, P12c, P12d on FLORES-32 UK (separately for rot on and rot off)
    for rkey, st in sorted(runs_stats.items()):
        run = run_objs[rkey]
        v2_st = report["runs"][rkey]["v2_status"]
        if v2_st == "failed":
            continue
        rot_tag = "rot_off" if is_rot_off(run.backend) else "rot_on"
        if run.corpus == "flores32" and run.lang == "uk":
            if run.wtype == "q8_0":
                if run.model in QK_NORM_MODELS:
                    val_a = {cfg_name(c): rule_p12ab(st[c]) for c in (("q4_0", "f16"), ("q4_0", "q4_0")) if c in st}
                    report[f"P12a_{rot_tag}"][rkey] = val_a
                    if rot_tag == "rot_on":
                        report["P12a"][rkey] = val_a
                if run.model in NO_BIAS_NO_QKNORM_MODELS:
                    val_b = {cfg_name(c): rule_p12ab(st[c]) for c in (("q4_0", "f16"), ("q4_0", "q4_0")) if c in st}
                    report[f"P12b_{rot_tag}"][rkey] = val_b
                    if rot_tag == "rot_on":
                        report["P12b"][rkey] = val_b
                if ("q8_0", "q8_0") in st:
                    val_c = rule_p12c(st[("q8_0", "q8_0")])
                    report[f"P12c_{rot_tag}"][rkey] = val_c
                    if rot_tag == "rot_on":
                        report["P12c"][rkey] = val_c
            for c, s in st.items():
                if c != BASE and point(s, "rel_en_pp") >= 1.0:
                    val_d = rule_p12d(s)
                    report[f"P12d_{rot_tag}"][f"{rkey}:{cfg_name(c)}"] = val_d
                    if rot_tag == "rot_on":
                        report["P12d"][f"{rkey}:{cfg_name(c)}"] = val_d

    # Paired rot on vs rot off comparison (CUDA Q8_0, FLORES-32 UK)
    def _f16_ppl(run_obj: Run, lg: str) -> float:
        sc = M.read_scores(run_obj.dir / f"{cfg_name(BASE)}_{lg}.txt")
        tot_n = sum(v[0] for v in sc.values())
        tot_nll = sum(v[1] for v in sc.values())
        return float(np.exp(tot_nll / tot_n))

    all_models = sorted({r.model for r in run_objs.values() if r.corpus == "flores32" and r.lang == "uk"})
    for m in all_models:
        k_on = f"flores32/uk/{m}.cuda.q8_0"
        k_off = f"flores32/uk/{m}.cuda-norot.q8_0"
        if k_on not in runs_stats or k_off not in runs_stats:
            continue
        if report["runs"][k_on]["v2_status"] == "failed" or report["runs"][k_off]["v2_status"] == "failed":
            continue
        r_on, r_off = run_objs[k_on], run_objs[k_off]
        ppl_on_en, ppl_off_en = _f16_ppl(r_on, "en"), _f16_ppl(r_off, "en")
        ppl_on_uk, ppl_off_uk = _f16_ppl(r_on, "uk"), _f16_ppl(r_off, "uk")
        cfgs_cmp = {}
        for c in (("q8_0", "q8_0"), ("q4_0", "f16"), ("f16", "q4_0"), ("q4_0", "q4_0")):
            if c in runs_stats[k_on] and c in runs_stats[k_off]:
                s_on, s_off = runs_stats[k_on][c], runs_stats[k_off][c]
                d_en = diff(s_off, s_on, "rel_en_pp")
                d_l = diff(s_off, s_on, "rel_l_pp")
                d_r = diff(s_off, s_on, "R_pp")
                cfgs_cmp[cfg_name(c)] = dict(
                    rel_en_on=point(s_on, "rel_en_pp"),
                    rel_en_off=point(s_off, "rel_en_pp"),
                    delta_rel_en_off_minus_on=d_en["diff"],
                    delta_rel_en_ci=d_en["ci"],
                    rel_uk_on=point(s_on, "rel_l_pp"),
                    rel_uk_off=point(s_off, "rel_l_pp"),
                    delta_rel_uk_off_minus_on=d_l["diff"],
                    delta_rel_uk_ci=d_l["ci"],
                    R_on=point(s_on, "R_pp"),
                    R_off=point(s_off, "R_pp"),
                    delta_R_off_minus_on=d_r["diff"],
                    delta_R_ci=d_r["ci"],
                )
        report["rot_on_vs_off"][m] = dict(
            arch=ARCH_CLASS.get(m, "unknown"),
            f16_ppl_on=dict(en=ppl_on_en, uk=ppl_on_uk),
            f16_ppl_off=dict(en=ppl_off_en, uk=ppl_off_uk),
            f16_ppl_diff=dict(en=ppl_off_en - ppl_on_en, uk=ppl_off_uk - ppl_on_uk),
            configs=cfgs_cmp,
        )

    # Evaluate P12e: weights x cache on FLORES-32 UK (paired over windows, rot on)
    if "flores32" in corpus_idx:
        idx32 = corpus_idx["flores32"]
        models_be = sorted({(r.model, r.backend) for r in run_objs.values() if r.corpus == "flores32" and r.lang == "uk" and not is_rot_off(r.backend)})
        for m, be in models_be:
            k8 = f"flores32/uk/{m}.{be}.q8_0"
            k4 = f"flores32/uk/{m}.{be}.q4_k_m"
            k3 = f"flores32/uk/{m}.{be}.q3_k_m"
            kf = f"flores32/uk/{m}.{be}.f16"
            if k8 in runs_stats and k4 in runs_stats and ("q4_0", "q4_0") in runs_stats[k8] and ("q4_0", "q4_0") in runs_stats[k4]:
                if report["runs"][k8]["v2_status"] == "failed" or report["runs"][k4]["v2_status"] == "failed":
                    continue
                s8 = runs_stats[k8][("q4_0", "q4_0")]
                s4 = runs_stats[k4][("q4_0", "q4_0")]
                dw = diff(s4, s8, "R_pp")
                v = "confirmed" if dw["ci"][0] >= 0 else "refuted" if dw["ci"][1] < 0 else "inconclusive"
                # Descriptive shared-baseline additivity check relative to (Q8_0, f16/f16)
                r8_dir = run_objs[k8].dir
                r4_obj = run_objs[k4]
                st_w_only = r4_obj.stats(("f16", "f16"), idx32, base_dir=r8_dir, base_cfg=BASE)
                st_both = r4_obj.stats(("q4_0", "q4_0"), idx32, base_dir=r8_dir, base_cfg=BASE)
                inter_boot = st_both["boot"]["R_pp"] - (st_w_only["boot"]["R_pp"] + s8["boot"]["R_pp"])
                inter_pt = point(st_both, "R_pp") - (point(st_w_only, "R_pp") + point(s8, "R_pp"))
                entry = dict(
                    verdict=v,
                    R_q4km=point(s4, "R_pp"),
                    R_q8=point(s8, "R_pp"),
                    delta_R_q4km_minus_q8=dw["diff"],
                    delta_R_ci=dw["ci"],
                    descriptive_shared_baseline_q8_f16=dict(
                        R_w_only=point(st_w_only, "R_pp"),
                        R_kv_only=point(s8, "R_pp"),
                        R_both=point(st_both, "R_pp"),
                        interaction_I_pp=inter_pt,
                        interaction_I_ci=list(ci(inter_boot)),
                    ),
                )
                if k3 in runs_stats and ("q4_0", "q4_0") in runs_stats[k3]:
                    r3_obj = run_objs[k3]
                    s3 = runs_stats[k3][("q4_0", "q4_0")]
                    st3_w = r3_obj.stats(("f16", "f16"), idx32, base_dir=r8_dir, base_cfg=BASE)
                    st3_b = r3_obj.stats(("q4_0", "q4_0"), idx32, base_dir=r8_dir, base_cfg=BASE)
                    ib3 = st3_b["boot"]["R_pp"] - (st3_w["boot"]["R_pp"] + s8["boot"]["R_pp"])
                    ip3 = point(st3_b, "R_pp") - (point(st3_w, "R_pp") + point(s8, "R_pp"))
                    entry["descriptive_q3km"] = dict(
                        R_q3km_own_base=point(s3, "R_pp"),
                        R_w_only_vs_q8=point(st3_w, "R_pp"),
                        R_both_vs_q8=point(st3_b, "R_pp"),
                        interaction_I_pp=ip3,
                        interaction_I_ci=list(ci(ib3)),
                    )
                if kf in runs_stats and ("q4_0", "q4_0") in runs_stats[kf]:
                    entry["descriptive_f16"] = dict(R_f16_own_base=point(runs_stats[kf][("q4_0", "q4_0")], "R_pp"))
                report["P12e"][f"{m}.{be}"] = entry

    # Evaluate P12f: Spectra TriLM vs FloatLM ratio_lt4 under q4_0/q4_0
    for sp in SPECTRA_PAIRS:
        mt, bt, wt = sp["trilm"]
        mf, bf, wf = sp["floatlm"]
        kt = f"flores32/uk/{mt}.{bt}.{wt}"
        kf = f"flores32/uk/{mf}.{bf}.{wf}"
        out = dict(pair=sp["name"], trilm=kt, floatlm=kf)
        if kt not in runs_stats or kf not in runs_stats or ("q4_0", "q4_0") not in runs_stats[kt] or ("q4_0", "q4_0") not in runs_stats[kf]:
            out["verdict"] = "not_evaluated"
            report["P12f"].append(out)
            continue
        if report["runs"][kt]["v2_status"] == "failed" or report["runs"][kf]["v2_status"] == "failed":
            out["verdict"] = "not_evaluated"
            out["reason"] = "v2_failed"
            report["P12f"].append(out)
            continue
        st_t = runs_stats[kt][("q4_0", "q4_0")]
        st_f = runs_stats[kf][("q4_0", "q4_0")]
        out["trilm_defined"] = st_t["defined"]
        out["floatlm_defined"] = st_f["defined"]
        out["ratio_lt4_trilm"] = point(st_t, "ratio_lt4")
        out["ratio_lt4_trilm_ci"] = list(ci(st_t["boot"]["ratio_lt4"]))
        out["ratio_lt4_floatlm"] = point(st_f, "ratio_lt4")
        out["ratio_lt4_floatlm_ci"] = list(ci(st_f["boot"]["ratio_lt4"]))
        out["rel_en_trilm"] = point(st_t, "rel_en_pp")
        out["rel_en_floatlm"] = point(st_f, "rel_en_pp")
        if not (st_t["defined"] and st_f["defined"]):
            out["verdict"] = "undefined"
        else:
            d = diff(st_t, st_f, "ratio_lt4")
            out["delta_ratio_lt4"] = d["diff"]
            out["delta_ratio_lt4_ci"] = d["ci"]
            out["verdict"] = "confirmed" if d["ci"][0] > 0 else "refuted" if d["ci"][1] < 0 else "inconclusive"
        report["P12f"].append(out)

    # Descriptive Gemma-3 / MamayLM v1.0 / Lapa triplet
    for m in ("gemma-3-12b-it", "mamaylm-gemma-3-12b-it-v1.0", "lapa-12b-pt", "lapa-v0.1.2-instruct"):
        for w in ("q8_0", "q4_k_m", "q3_k_m"):
            rk = f"flores32/uk/{m}.cuda.{w}"
            if rk in runs_stats and ("q4_0", "q4_0") in runs_stats[rk]:
                s = runs_stats[rk][("q4_0", "q4_0")]
                report["gemma3_triplet"].append(dict(
                    model=m, wtype=w, v2_status=report["runs"][rk]["v2_status"],
                    phi_uk=point(s, "phi"), kappa_uk=point(s, "kappa"), kappa_ci=list(ci(s["boot"]["kappa"])),
                    rel_en_pp=point(s, "rel_en_pp"), rel_uk_pp=point(s, "rel_l_pp"),
                    R_pp=point(s, "R_pp"), R_ci=list(ci(s["boot"]["R_pp"])),
                ))

    def _stability(subset):
        return dict(
            n_cells_rel_en_ge_1=len(subset),
            n_R_gt_0=sum(1 for r in subset if r["R_pp"] > 0),
            n_R_ci_gt_0=sum(1 for r in subset if r["R_pp_lo"] > 0),
            n_R_ci_lt_0=sum(1 for r in subset if r["R_pp_hi"] < 0),
        )

    # Stability checks across all qualifying cells (rel_en_pp >= 1.0, valid V2)
    valid_dmg = [
        r for r in rows
        if (r["type_k"], r["type_v"]) != BASE and r["v2_status"] != "failed" and r["rel_en_pp"] >= 1.0
    ]
    report["stability_checks"] = _stability(valid_dmg)
    report["stability_checks_rot_on"] = _stability([r for r in valid_dmg if not is_rot_off(r["backend"])])
    report["stability_checks_rot_off"] = _stability([r for r in valid_dmg if is_rot_off(r["backend"])])

    (RUN / "verdict.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    if rows:
        with open(RUN / "table_survey.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"analyze_survey: {len(rows)} rows, {len(report['runs'])} runs, stability_on={report['stability_checks_rot_on']}, stability_off={report['stability_checks_rot_off']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
