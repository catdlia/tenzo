#!/usr/bin/env python3
"""Independent D-A19 recount for both sibling pairs from raw windows.csv.

Pairs:
  9b: mamaylm-9b (ukr) vs bggpt-9b (bul), base Gemma-2-9B-IT; rot0 core_da18 (cloud @cd3431cb),
      rot1/rot2 core_da19 (cloud @cd3431cb), all on A100.
  7b: bielik-7b (pol) vs leolm-7b (deu), base Mistral-7B; rot0 support/data legacy32 (bits branch),
      rot1/rot2 core_da19 (cloud @cd3431cb), all on L4.
Own code; no imports of scripts/bits_da*.py. Does not open core da19 verdict files.
Rule §15 per rotation/corpus: eA = delta[other][langA] - delta[own][langA],
eB = delta[own][langB] - delta[other][langB], mean = 0.5*(eA+eB);
not repeated first if mean hi < 0.12; repeated if both language lower bounds > 0; else undetermined.
Stability §23: rot1 and rot2 both repeated on both corpora. Paired window bootstrap 10 000, seed 0.
"""
from __future__ import annotations

import csv
import functools
import io
import json
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
HERE = pathlib.Path(__file__).resolve().parent
CLOUD_REF = "cd3431cb"
BITS_REF = "origin/claude/2026-12-22-bits"
LEVELS = (8, 11, 16, 23, 32, 64)
PAIRS = {
    "9b": {"models": (("mamaylm-9b", "ukr"), ("bggpt-9b", "bul")), "ids_group": "gemma2"},
    "7b": {"models": (("bielik-7b", "pol"), ("leolm-7b", "deu")), "ids_group": "mistral"},
}
B, SEED = 10000, 0


@functools.lru_cache(maxsize=None)
def show(ref: str, path: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{ref}:{path}"], text=True)


def meta_of(ref: str, path: str) -> dict:
    return json.loads(show(ref, f"{path}/meta.json"))


def load_windows(ref: str, path: str, corpus: str) -> dict:
    text = show(ref, f"{path}/windows.csv")
    raw = {}
    for r in csv.DictReader(io.StringIO(text)):
        if r.get("variant") not in (None, "", "a"):
            continue
        if r.get("partner"):
            continue
        if r.get("corpus") != corpus:
            continue
        lang, sch = r["lang"], r["scheme"]
        if sch == "fp":
            key = "fp"
        elif sch.startswith("u") and sch[1:].isdigit() and int(sch[1:]) in LEVELS:
            key = int(sch[1:])
        else:
            continue
        kl = float(r["kl_sum"]) if "kl_sum" in r and r["kl_sum"] != "" else float(r["kl"])
        raw.setdefault(lang, {}).setdefault(key, {})[int(r["window"])] = (float(r["n"]), kl)
    out = {}
    for lang, by in raw.items():
        out[lang] = {}
        for key, byw in by.items():
            ws = sorted(byw)
            out[lang][key] = dict(w=np.array(ws, dtype=int),
                                  n=np.array([byw[w][0] for w in ws], dtype=float),
                                  kl=np.array([byw[w][1] for w in ws], dtype=float))
    return out


def meta_rot(m: dict):
    args = m.get("args") if isinstance(m.get("args"), dict) else {}
    rp = m.get("rot_pre", args.get("rot_pre"))
    rs = m.get("rot_seed", args.get("rot_seed"))
    if rp is None or rs is None:
        return None
    return int(rp), int(rs)


def meta_eager(m: dict, corpus: str, langs) -> float | None:
    if "eager_max_abs_dlp" in m:
        return float(m["eager_max_abs_dlp"])
    runs = m.get("runs")
    if isinstance(runs, dict) and runs:
        vals = []
        for lang in langs:
            r = runs.get(f"{corpus}_{lang}")
            if not isinstance(r, dict) or r.get("eager_max_abs_dlp") is None:
                return None
            vals.append(float(r["eager_max_abs_dlp"]))
        return max(vals) if vals else None
    return None


def meta_hw(m: dict):
    info = m.get("info", {}) if isinstance(m.get("info"), dict) else {}
    gpus = info.get("gpus")
    gpu = tuple(gpus) if gpus else ((info.get("device"),) if info.get("device") else ())
    gpu_name = m.get("gpu_name")
    if not gpu and gpu_name:
        gpu = (gpu_name,)
    if not gpu_name and len(gpu) == 1:
        gpu_name = gpu[0]
    return gpu, gpu_name, info.get("torch"), info.get("transformers")


def draws(b=B, nw=32, seed=SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nw, (b, nw))
    C = np.zeros((b + 1, nw), dtype=float)
    C[0] = 1.0
    np.add.at(C, (np.repeat(np.arange(1, b + 1), nw), idx.ravel()), 1.0)
    return C


def ci(arr) -> dict:
    arr = np.asarray(arr, dtype=float)
    x = arr[1:][np.isfinite(arr[1:])]
    return dict(point=float(arr[0]), lo=float(np.percentile(x, 2.5)), hi=float(np.percentile(x, 97.5)),
                nan=int((~np.isfinite(arr[1:])).sum()))


def cross_delta(curves: dict, target: np.ndarray) -> np.ndarray:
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
    return np.clip(d, -1.0, 2.0)


def delta_boot(w: dict, lang: str, C: np.ndarray) -> np.ndarray:
    en = w["eng"][16]
    target = (C @ en["kl"]) / (C @ en["n"])
    curves = {L: (C @ w[lang][L]["kl"]) / (C @ w[lang][L]["n"]) for L in LEVELS}
    return cross_delta(curves, target)


def fmt(q: dict) -> str:
    return f"{q['point']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}]"


def main() -> int:
    reasons = []
    C = draws()
    out = dict(cloud_ref=CLOUD_REF, bits_ref=subprocess.check_output(
        ["git", "-C", str(ROOT), "rev-parse", "--short", BITS_REF], text=True).strip(),
        bootstrap=dict(draws=B, seed=SEED, method="paired 32 windows, default_rng(0)"), pairs={})
    for pair, spec in PAIRS.items():
        (mA, lA), (mB, lB) = spec["models"]
        langs = ("eng", lA, lB)
        refs = {}
        if pair == "9b":
            for m in (mA, mB):
                refs[m, "0"] = (CLOUD_REF, f"results/2026-12-22_req/core_da18/{m}")
        else:
            for m in (mA, mB):
                refs[m, "0"] = (BITS_REF, f"results/2026-12-22_support/data/{m}.legacy32")
        for m in (mA, mB):
            for k in ("1", "2"):
                refs[m, k] = (CLOUD_REF, f"results/2026-12-22_req/core_da19/{m}/rot{k}")
        loaded, metas = {}, {}
        for (m, k), (ref, path) in refs.items():
            meta = meta_of(ref, path)
            metas[m, k] = meta
            mr = meta_rot(meta)
            if k == "0":
                if pair == "9b" and mr != (0, 0):
                    reasons.append(f"{pair} {m}/0 rotation {mr} != (0,0)")
                if pair == "7b" and mr not in (None, (0, 0)):
                    reasons.append(f"{pair} {m}/0 rotation {mr} not default/(0,0)")
            elif mr != (int(k), 0):
                reasons.append(f"{pair} {m}/{k} rotation {mr} != ({k},0)")
            if meta.get("ids_group") != spec["ids_group"]:
                reasons.append(f"{pair} {m}/{k} ids_group {meta.get('ids_group')} != {spec['ids_group']}")
            for corp in ("ntrex", "wmt24pp"):
                eg = meta_eager(meta, corp, langs)
                if eg is None or eg >= 1e-3:
                    reasons.append(f"{pair} {m}/{k}/{corp} eager gate {eg}")
                w = load_windows(ref, path, corp)
                loaded[m, k, corp] = w
                for lang in langs:
                    if lang not in w or any(L not in w[lang] for L in LEVELS):
                        reasons.append(f"{pair} {m}/{k}/{corp} missing {lang}/u8..u64")
                        continue
                    if not all(np.array_equal(w[lang][L]["n"], w[lang]["fp"]["n"]) for L in LEVELS):
                        reasons.append(f"{pair} {m}/{k}/{corp}/{lang} n differs across schemes")
                    ks = [w[lang][L]["kl"].sum() for L in LEVELS]
                    if not np.all(np.isfinite(ks)) or not all(np.diff(ks) < 0):
                        reasons.append(f"{pair} {m}/{k}/{corp}/{lang} KL not falling/finite")
        hws = {key: meta_hw(m) for key, m in metas.items()}
        if any(h[2] is None or h[3] is None or not h[0] for h in hws.values()):
            reasons.append(f"{pair} incomplete hardware meta: {hws}")
        elif pair == "9b":
            if len(set(hws.values())) > 1:
                reasons.append(f"9b rotations share not exact hardware: {sorted(map(str, set(hws.values())))}")
        else:
            # 7B: exact NVIDIA L4 for all rotations; rot1/2 exact same hardware; rot0 version difference allowed/logged
            for key, h in hws.items():
                if not (len(h[0]) == 1 and str(h[0][0]).strip() == "NVIDIA L4"):
                    reasons.append(f"7b {key} not exact NVIDIA L4: {h[0]}")
            k12 = {key: hws[key] for key in hws if key[1] in ("1", "2")}
            if len(set(k12.values())) > 1:
                reasons.append(f"7b rot1/rot2 hardware differ: {sorted(map(str, set(k12.values())))}")
        # token counts equal across both models and all rotations
        for corp in ("ntrex", "wmt24pp"):
            ref = loaded[mA, "0", corp]
            for m in (mA, mB):
                for k in ("0", "1", "2"):
                    w = loaded[m, k, corp]
                    for lang in langs:
                        if not np.array_equal(ref[lang]["fp"]["n"], w[lang]["fp"]["n"]):
                            reasons.append(f"{pair} tokens differ {m}/{k}/{corp}/{lang}")
        if reasons:
            continue
        pout = dict(models={mA: lA, mB: lB}, corpora={})
        if pair == "7b":
            ref_hw = hws[mA, "1"]
            diffs = []
            for key in sorted(hws):
                if key[1] == "0" and hws[key] != ref_hw:
                    diffs.append(dict(model=key[0], rot0=dict(gpu=hws[key][0], gpu_name=hws[key][1],
                                                              torch=hws[key][2], transformers=hws[key][3]),
                                      rot12=dict(gpu=ref_hw[0], gpu_name=ref_hw[1],
                                                 torch=ref_hw[2], transformers=ref_hw[3])))
            pout["rot0_version_differences_logged"] = diffs
        for corp in ("ntrex", "wmt24pp"):
            effs = {}
            for k in ("0", "1", "2"):
                w = {mA: loaded[mA, k, corp], mB: loaded[mB, k, corp]}
                d = {m: {lang: delta_boot(w[m], lang, C) for lang in langs} for m in (mA, mB)}
                eA = d[mB][lA] - d[mA][lA]
                eB = d[mA][lB] - d[mB][lB]
                em = 0.5 * (eA + eB)
                qA, qB, qM = ci(eA), ci(eB), ci(em)
                verdict = ("не повторено" if qM["hi"] < 0.12 else
                           "повторено" if qA["lo"] > 0 and qB["lo"] > 0 else "невизначено")
                effs[k] = dict(langA=qA, langB=qB, mean=qM, verdict=verdict, boot_mean=em)
                print(f"{pair} {corp} rot{k}: {verdict} mean {fmt(qM)} {lA} {fmt(qA)} {lB} {fmt(qB)}")
            mean3 = ci((effs["0"]["boot_mean"] + effs["1"]["boot_mean"] + effs["2"]["boot_mean"]) / 3.0)
            comp = {}
            for k in ("1", "2"):
                comp[k] = dict(
                    max_abs_diff_vs_rot0=abs(effs[k]["mean"]["point"] - effs["0"]["mean"]["point"]),
                    abs_point_diff_langA=abs(effs[k]["langA"]["point"] - effs["0"]["langA"]["point"]),
                    abs_point_diff_langB=abs(effs[k]["langB"]["point"] - effs["0"]["langB"]["point"]),
                    diff_vs_rot0=ci(effs[k]["boot_mean"] - effs["0"]["boot_mean"]),
                )
                comp[k]["mean_three"] = mean3
            max_abs_vs0 = max(comp[k]["max_abs_diff_vs_rot0"] for k in ("1", "2"))
            bad = [k for k in ("1", "2") if effs[k]["verdict"] == "не повторено"]
            und = [k for k in ("1", "2") if effs[k]["verdict"] == "невизначено"]
            if bad:
                stability = "не повторено: " + ", ".join(f"обертання {k} на {corp}" for k in bad)
            elif not und and all(effs[k]["verdict"] == "повторено" for k in ("1", "2")):
                stability = "стійко до обертання"
            else:
                stability = "невизначено для обертання " + ",".join(und)
            pout["corpora"][corp] = dict(
                rotations={k: {kk: vv for kk, vv in v.items() if kk != "boot_mean"} for k, v in effs.items()},
                comparisons=comp, max_abs_diff_vs_rot0=max_abs_vs0,
                mean_three=mean3, stability=stability)
            print(f"{pair} {corp} stability: {stability}; max|k-0| {max_abs_vs0:.4f}; mean_three {fmt(mean3)}")
        bads = [c for c in ("ntrex", "wmt24pp") if "не повторено" in pout["corpora"][c]["stability"]]
        if bads:
            pout["stability"] = "не повторено (" + "; ".join(f"{c}: {pout['corpora'][c]['stability']}" for c in bads) + ")"
        elif all(pout["corpora"][c]["stability"] == "стійко до обертання" for c in ("ntrex", "wmt24pp")):
            pout["stability"] = "стійко до обертання"
        else:
            und_c = [c for c in ("ntrex", "wmt24pp") if pout["corpora"][c]["stability"] != "стійко до обертання"]
            pout["stability"] = "невизначено (" + "; ".join(f"{c}: {pout['corpora'][c]['stability']}" for c in und_c) + ")"
        pout["max_abs_diff_vs_rot0"] = max(pout["corpora"][c]["max_abs_diff_vs_rot0"] for c in ("ntrex", "wmt24pp"))
        pout["mean_three"] = {c: pout["corpora"][c]["mean_three"] for c in ("ntrex", "wmt24pp")}
        out["pairs"][pair] = pout
    out["gates"] = dict(passed=not reasons, reasons=sorted(set(reasons)))
    if reasons:
        print("GATES FAILED:", sorted(set(reasons)))
        return 1
    (HERE / "recount_da19.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    lines = [
        "# D-A19 independent recount: 9B and 7B sibling pairs under rotations 0/1/2",
        "",
        f"Raw windows: cloud `{CLOUD_REF}` (9B rot0 core_da18; rot1/2 both pairs core_da19) and `{BITS_REF}` "
        f"@{out['bits_ref']} (7B rot0 support/data legacy32). Own code; core da19 verdict not opened before these numbers.",
        "Rule §15 per rotation/corpus: delta(L=16) crossing vs own English; mean of pair contrasts; "
        "not repeated if mean hi < 0.12; repeated if both language lower bounds > 0; else undetermined. "
        "Bootstrap 10 000 paired over windows, seed 0.",
        "",
        "## Gates",
        "All gates passed: rotation meta (0/0 and (k,0)), eager <1e-3, ids_group per pair, exact hardware "
        "(9B same A100-SXM4-40GB/torch/transformers; 7B exact NVIDIA L4, rot1/2 identical), "
        "KL strictly falling, identical fp token counts across both models and rotations for eng + pair languages.",
        "",
    ]
    for pair in ("9b", "7b"):
        p = out["pairs"][pair]
        lines += [f"## Pair {pair}", "",
                  f"Models: {p['models']}; overall stability: **{p['stability']}**; "
                  f"max|effect(k)-effect(0)| = {p['max_abs_diff_vs_rot0']:.4f}.", ""]
        for corp in ("ntrex", "wmt24pp"):
            c = p["corpora"][corp]
            lines += [f"### {corp} — {c['stability']}", "",
                      "| Rot | langA (95% CI) | langB (95% CI) | mean (95% CI) | Verdict |",
                      "|---|---|---|---|---|"]
            for k in ("0", "1", "2"):
                r = c["rotations"][k]
                lines.append(f"| {k} | {fmt(r['langA'])} | {fmt(r['langB'])} | {fmt(r['mean'])} | **{r['verdict']}** |")
            lines += ["", f"- mean three rotations: {fmt(c['mean_three'])}",
                      f"- max|effect(k)-effect(0)|: " + ", ".join(
                          f"rot{k} = {c['comparisons'][k]['max_abs_diff_vs_rot0']:.4f}" for k in ("1", "2")), ""]
    (HERE / "RECOUNT_DA19.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", HERE / "RECOUNT_DA19.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
