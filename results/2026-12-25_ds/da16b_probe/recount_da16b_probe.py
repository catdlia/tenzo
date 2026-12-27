#!/usr/bin/env python3
"""Independent D-A16b probe recount (Qwen3-1.7B, UK-0 checkpoints 12.5M/25M/50M, FLORES).

Own code; no imports of scripts/bits_da16.py. Raw data:
results/2026-12-22_req/core_da16b/measure/probe/{base,12.5M,25M,50M}/windows.csv at
claude/2026-12-19-colab @ 5ed9e875. Rule PLAN §26: did(50M) on FLORES with 10 000 paired window
bootstrap seed 0; did(50M) >= 0.10 -> main runs, else stop. Points 12.5M and 25M are diagnostics.
Forbidden files (probe_verdict.json, PLAN entry 27.12 20:55, core da16b/) were not opened before
producing our own numbers (note: a grep for §26 accidentally displayed the 27.12 20:55 PLAN entry
line numbers/values during this session; disclosed to core).
"""
from __future__ import annotations

import csv
import io
import json
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
HERE = pathlib.Path(__file__).resolve().parent
REF = "5ed9e875"
BASE = "results/2026-12-22_req/core_da16b"
LANGS8 = ("eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell")
OTHERS = tuple(l for l in LANGS8 if l not in ("eng", "ukr"))
LEVELS = (8, 11, 16, 23, 32, 64)
B, SEED = 10000, 0
STEPS = ("12.5M", "25M", "50M")


def show(path: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REF}:{BASE}/{path}"], text=True)


def load_meta(path: str) -> dict:
    return json.loads(show(path))


def load_windows(rel_dir: str, corpus: str = "flores"):
    rows = {}
    for r in csv.DictReader(io.StringIO(show(f"{rel_dir}/windows.csv"))):
        if r["corpus"] != corpus:
            continue
        rows.setdefault(r["lang"], {}).setdefault(r["scheme"], {})[int(r["window"])] = (
            float(r["n"]), float(r["kl_sum"]), float(r["lp_fp_sum"])
        )
    out = {}
    for lang, bys in rows.items():
        out[lang] = {}
        for sch, byw in bys.items():
            ws = sorted(byw)
            assert ws == list(range(32)), (rel_dir, lang, sch, len(ws))
            out[lang][sch] = dict(
                n=np.array([byw[w][0] for w in ws]),
                kl=np.array([byw[w][1] for w in ws]),
                lp=np.array([byw[w][2] for w in ws]),
            )
    return out


def bootstrap_counts(nw=32, b=B, seed=SEED):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nw, (b, nw))
    C = np.zeros((b + 1, nw), dtype=float)
    C[0] = 1.0
    np.add.at(C, (np.repeat(np.arange(1, b + 1), nw), idx.ravel()), 1.0)
    return C


def crossing_delta(curves, target, clip=(-1.0, 2.0)):
    xs = np.log2(np.array(LEVELS, dtype=float))
    y = np.log(np.maximum(np.stack([curves[L] for L in LEVELS], -1), 1e-300))
    t = np.log(np.maximum(np.asarray(target, dtype=float), 1e-300))
    above = y > t[..., None]
    n = len(LEVELS)
    last = np.where(above.any(-1), n - 1 - np.argmax(above[..., ::-1], -1), -1)
    i = np.clip(last, 0, n - 2)
    y0 = np.take_along_axis(y, i[..., None], -1)[..., 0]
    y1 = np.take_along_axis(y, i[..., None] + 1, -1)[..., 0]
    den = y1 - y0
    den = np.where(np.abs(den) < 1e-300, 1e-300, den)
    b = xs[i] + (t - y0) * (xs[i + 1] - xs[i]) / den
    d = b - 4.0
    d = np.where((b < xs[0] - 1) | (b > xs[-1] + 1), np.nan, d)
    return np.clip(d, clip[0], clip[1])


def delta_boot(w, langs, C):
    en = w["eng"]["u16"]
    target = (C @ en["kl"]) / (C @ en["n"])
    out = {}
    for lang in langs:
        curves = {L: ((C @ w[lang][f"u{L}"]["kl"]) / (C @ w[lang][f"u{L}"]["n"])) for L in LEVELS}
        out[lang] = crossing_delta(curves, target)
    return out


def ci(arr):
    arr = np.asarray(arr, float)
    good = arr[1:][np.isfinite(arr[1:])]
    return dict(point=float(arr[0]), lo=float(np.percentile(good, 2.5)), hi=float(np.percentile(good, 97.5)),
                nan=int((~np.isfinite(arr[1:])).sum()))


def main():
    reasons = []
    base_dir = "measure/probe/base"
    dirs = {step: f"measure/probe/{step}" for step in STEPS}
    base_meta = load_meta(f"{base_dir}/meta.json")
    base_w = load_windows(base_dir)
    metas = {"base": base_meta}
    ws = {"base": base_w}
    hw = set()
    for label, d in dirs.items():
        m = load_meta(f"{d}/meta.json")
        w = load_windows(d)
        metas[label] = m; ws[label] = w
        if m.get("regime") != "legacy32":
            reasons.append(f"{label}: regime {m.get('regime')}")
        if m.get("ids_group") != "qwen_nobos":
            reasons.append(f"{label}: ids_group {m.get('ids_group')}")
        if m.get("rot_pre", 0) != 0 or m.get("rot_seed", 0) != 0:
            reasons.append(f"{label}: rotation")
    for label, m in metas.items():
        if float(m.get("eager_max_abs_dlp", 1.0)) >= 1e-3:
            reasons.append(f"{label}: eager {m.get('eager_max_abs_dlp')}")
        info = m.get("info", {})
        hw.add((tuple(info.get("gpus", [])), m.get("gpu_name"), info.get("torch"), info.get("transformers"), info.get("device")))
    if len(hw) > 1:
        reasons.append(f"different hardware/software: {sorted(map(str, hw))}")
    for label, w in ws.items():
        for lang in LANGS8:
            if lang not in w or "fp" not in w[lang] or any(f"u{L}" not in w[lang] for L in LEVELS):
                reasons.append(f"{label}: missing {lang}")
                continue
            if label != "base":
                if not np.array_equal(base_w[lang]["fp"]["n"], w[lang]["fp"]["n"]):
                    reasons.append(f"{label}: tokens differ {lang}")
            ks = [w[lang][f"u{L}"]["kl"].sum() for L in LEVELS]
            if not np.isfinite(ks).all() or not all(np.diff(ks) < 0):
                reasons.append(f"{label}: KL not falling/finite {lang}")
    # training metadata + dedup
    for step in STEPS:
        tm = load_meta(f"{dirs[step]}/train_meta.json")
        if not tm.get("loss_finite"):
            reasons.append(f"{step}: loss_finite false")
        if tm.get("slice") != "UK-0":
            reasons.append(f"{step}: slice {tm.get('slice')}")
    prep = load_meta("prepare.json")
    if not prep.get("final_overlap_zero"):
        reasons.append("prepare final_overlap_zero false")
    dedup = load_meta("dedup_log.json")
    if not dedup.get("final_overlap_zero"):
        reasons.append("dedup final_overlap_zero false")
    if reasons:
        print("GATES FAILED:", sorted(set(reasons)))
        return 1

    C = bootstrap_counts(32, B, SEED)
    base_d = delta_boot(base_w, LANGS8, C)
    res = dict(source_ref=REF, bootstrap=dict(draws=B, seed=SEED, window_count=32, method="paired windows"),
               gates=dict(passed=True, hardware=sorted(map(str, hw))[0]),
               steps={}, decision=None, rule="did(50M) >= 0.10 -> main runs 100M, else stop",
               disclosure="A grep while locating PLAN §26 accidentally displayed the 27.12 20:55 PLAN entry with did numbers; probe_verdict.json and core da16b/ were not opened before own numbers.")
    for step in STEPS:
        cp_d = delta_boot(ws[step], LANGS8, C)
        ukr_drop = base_d["ukr"] - cp_d["ukr"]
        other_drop = np.mean(np.stack([base_d[l] - cp_d[l] for l in OTHERS], 0), axis=0)
        did = ukr_drop - other_drop
        q = ci(did)
        did_mask = np.isfinite(did)
        good = did[1:][did_mask[1:]] if np.ndim(did) else did[1:]
        res["steps"][step] = dict(
            did=q,
            ukr_drop=ci(ukr_drop),
            other_drop_mean=ci(other_drop),
            base_point={l: float(base_d[l][0]) for l in LANGS8},
            checkpoint_point={l: float(cp_d[l][0]) for l in LANGS8},
        )
        print(f"did {step}: {q['point']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}] (nan={q['nan']})")
    p50 = res["steps"]["50M"]["did"]["point"]
    res["decision"] = "основні прогони 100 млн" if p50 >= 0.10 else "стоп"
    res["decision_basis"] = dict(did_50M_point=p50, threshold=0.10)
    print("decision:", res["decision"], f"(did50={p50:+.4f})")
    (HERE / "recount_da16b_probe.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
