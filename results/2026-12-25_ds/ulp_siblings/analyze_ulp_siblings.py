#!/usr/bin/env python3
"""Gates and analysis for the 32-window ULP perturbation of the 4B siblings and
the OLMo-2-1B / Qra-1b descriptive run (PLAN §27, 31.12 15:38).

Gates run before any effect is printed:
  1) reproduce old cache_siblings.json from committed old windows.csv;
  2) for every new run: n per window equals old, NLL_fp per window agrees with old
     relative <= 1e-4; KL of the new original is printed beside old without a gate.

4B siblings: delta = 0.5*log2(KL_lang/KL_eng) at u16 (the u16-only ULP measure used
in the first test); siblings() and bootstrap from scripts/bits_support.py.
OLMo/Qra: max |delta_change| over 32-window KL sums, window 0, and median over windows.
No verdicts are printed here.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import bits_analyze as A  # noqa: E402
import bits_support as BS  # noqa: E402

VARIANTS = ["orig"] + [f"step_alt_s{i}" for i in range(5)]
LANGS_CPU = ["eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell"]
M4 = ("mamaylm-4b", "bggpt-4b")
CACHE_PAIRS = [("mamaylm-4b", "bggpt-4b", "4b"), ("mamaylm-9b", "bggpt-9b", "9b"),
               ("bielik-7b", "leolm-7b", "7b")]


def old_windows_path(model: str) -> pathlib.Path:
    for base in ("results/2026-12-22_bits/data", "results/2026-12-22_support/data"):
        for suffix in (".legacy32", ".fp32"):
            p = ROOT / base / f"{model}{suffix}" / "windows.csv"
            if p.exists():
                return p
    raise FileNotFoundError(f"old windows.csv for {model} not found")


def parse_pairs():
    rows = list(csv.DictReader(open(ROOT / "results/2026-12-22_support/pairs.csv")))
    rev = {v: k for k, v in BS.CARD.items()}
    return [(r["base"], r["adapted"], rev[r["lang"]],
             tuple(rev[t] for t in r["other_languages_also_taught"].split())) for r in rows]


def reproduce_cache_siblings():
    needed = [m for a, b, _ in CACHE_PAIRS for m in (a, b)]
    mods = {m: A.Model(old_windows_path(m).parent) for m in needed}
    rng = np.random.default_rng(BS.SEED)
    CC = {"flores": A.draws(rng), "ntrex": A.draws(rng), "wmt24pp": A.draws(rng)}
    pairs = parse_pairs()
    got = {}
    for corpus in ("ntrex", "wmt24pp"):
        D = {m: {x: BS.delta16(mods[m], corpus, x, CC[corpus])[0] for x in BS.LANGS} for m in needed}
        sib = BS.siblings(D, pairs)
        for a, b, tag in CACHE_PAIRS:
            key = next(k for k in sib if k.startswith(f"{a} (") and f"/ {b} (" in k)
            got[f"{tag} {corpus}"] = sib[key]
    ref = json.loads((ROOT / "results/2026-12-22_support/cache_siblings.json").read_text())
    diffs = []
    for key, val in ref.items():
        if key not in got:
            continue
        for lang, q in val.items():
            if lang in ("verdict",):
                continue
            for k in ("point", "lo", "hi"):
                if isinstance(q, dict) and k in q:
                    diffs.append(abs(float(got[key][lang][k]) - float(q[k])))
    return dict(max_abs_diff=max(diffs), n_values=len(diffs), reproduced=got, reference=ref,
                ok=max(diffs) <= 1e-9 and len(diffs) > 0, CC=CC)


def read_new_run(root: pathlib.Path, model: str, corpus: str):
    p = root / model / corpus / "windows_ulp.csv"
    if not p.exists():
        return None, f"missing {p}"
    data = {}
    with open(p, newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] != model or r["corpus"] != corpus or r["scheme"] != "u16":
                continue
            try:
                w = int(r["window"])
                n = int(float(r["n"]))
                kl = float(r["kl_sum"])
                nf = float(r["nll_fp"])
            except Exception as e:
                return None, f"bad row in {p}: {e}"
            data.setdefault(r["lang"], {}).setdefault(w, {})[r["variant"]] = dict(n=n, kl_sum=kl, nll_fp=nf)
    for lang in data:
        for w in data[lang]:
            if sorted(data[lang][w]) != sorted(VARIANTS):
                return None, f"incomplete variants for {model} {corpus} {lang} w{w}"
    return data, None


def read_old_windows(model: str, corpus: str):
    out = {}
    with open(old_windows_path(model), newline="") as f:
        for r in csv.DictReader(f):
            if r["variant"] != "a" or r.get("partner") or r["corpus"] != corpus:
                continue
            if r["scheme"] not in ("u16", "fp"):
                continue
            lang, w = r["lang"], int(r["window"])
            e = out.setdefault((lang, w), {})
            if r["scheme"] == "u16":
                e["n"] = int(float(r["n"]))
                e["kl"] = float(r["kl"])
                e["nfp"] = float(r["nfp"])
            elif "n" not in e:
                e["n"] = int(float(r["n"]))
                e["nfp"] = float(r["nfp"])
    return out


def check_new_gate(data, old, model, corpus, langs, windows, tol=1e-4):
    errs = []
    max_rel = 0.0
    kl_table = {}
    for lang in langs:
        if lang not in data:
            errs.append(f"missing language {lang}")
            continue
        for w in windows:
            if w not in data[lang]:
                errs.append(f"missing {lang} w{w}")
                continue
            if (lang, w) not in old:
                errs.append(f"missing old row {lang} w{w}")
                continue
            o = old[(lang, w)]
            rows = data[lang][w]
            if any(r["n"] != rows["orig"]["n"] for r in rows.values()):
                errs.append(f"n differs between variants {lang} w{w}")
            n_ok = rows["orig"]["n"] == o["n"]
            if not n_ok:
                errs.append(f"n mismatch {lang} w{w}: new={rows['orig']['n']} old={o['n']}")
            denom = max(abs(o["nfp"]), 1e-12)
            rel = abs(rows["orig"]["nll_fp"] - o["nfp"]) / denom
            max_rel = max(max_rel, rel)
            if not (rel <= tol):
                errs.append(f"NLL fp mismatch {lang} w{w}: rel={rel:.3g}")
        if all(w in data.get(lang, {}) for w in windows) and all((lang, w) in old for w in windows):
            new_sum = sum(data[lang][w]["orig"]["kl_sum"] for w in windows)
            old_sum = sum(old[(lang, w)].get("kl", float("nan")) for w in windows)
            kl_table[lang] = dict(old_kl_sum=old_sum, new_kl_sum=new_sum,
                                  diff=new_sum - old_sum,
                                  rel=(new_sum - old_sum) / old_sum if old_sum else None)
    return dict(ok=not errs, errors=errs, max_nll_rel=max_rel, kl_orig_new_vs_old=kl_table)


def ratio_delta(kl_x, n_x, kl_eng, n_eng, C):
    kx = (C @ np.asarray(kl_x, float)) / (C @ np.asarray(n_x, float))
    ke = (C @ np.asarray(kl_eng, float)) / (C @ np.asarray(n_eng, float))
    return 0.5 * np.log2(kx / ke)


def compute_4b_effects(root: pathlib.Path, CC):
    pairs4 = [("gemma-3-4b-it", "mamaylm-4b", "ukr", ()),
              ("gemma-3-4b-it", "bggpt-4b", "bul", ())]
    out = {}
    for corpus in ("ntrex", "wmt24pp"):
        data = {m: read_new_run(root, m, corpus)[0] for m in M4}
        if any(v is None for v in data.values()):
            continue
        C = CC[corpus]
        out[corpus] = {}
        for v in VARIANTS:
            D = {}
            for m in M4:
                D[m] = {}
                eng = [data[m]["eng"][w][v] for w in range(32)]
                kl_e = [x["kl_sum"] for x in eng]
                n_e = [x["n"] for x in eng]
                for lang in ("ukr", "bul"):
                    rows = [data[m][lang][w][v] for w in range(32)]
                    D[m][lang] = ratio_delta([x["kl_sum"] for x in rows], [x["n"] for x in rows],
                                             kl_e, n_e, C)
            sib = BS.siblings(D, pairs4)
            key = next(k for k in sib if k.startswith("mamaylm-4b (ukr) / bggpt-4b (bul)"))
            out[corpus][v] = sib[key]
    return out


def delta_from_sums(kl_lang, n_lang, kl_eng, n_eng):
    return 0.5 * math.log2((kl_lang / n_lang) / (kl_eng / n_eng))


def compute_32w_one(data, model, corpus, old_first_json):
    out = {}
    for lang in LANGS_CPU:
        if lang == "eng" or lang not in data:
            continue
        for seed in range(5):
            v = f"step_alt_s{seed}"
            def row(w, var):
                return data[lang][w][var]
            def eng_row(w, var):
                return data["eng"][w][var]
            kl_l = sum(data[lang][w][v]["kl_sum"] for w in range(32))
            kl_l0 = sum(data[lang][w]["orig"]["kl_sum"] for w in range(32))
            n_l = sum(data[lang][w]["orig"]["n"] for w in range(32))
            kl_e = sum(data["eng"][w][v]["kl_sum"] for w in range(32))
            kl_e0 = sum(data["eng"][w]["orig"]["kl_sum"] for w in range(32))
            n_e = sum(data["eng"][w]["orig"]["n"] for w in range(32))
            dd32 = delta_from_sums(kl_l, n_l, kl_e, n_e) - delta_from_sums(kl_l0, n_l, kl_e0, n_e)
            kl_l_w = data[lang][0][v]["kl_sum"]; kl_l_w0 = data[lang][0]["orig"]["kl_sum"]
            n_l_w = data[lang][0]["orig"]["n"]
            kl_e_w = data["eng"][0][v]["kl_sum"]; kl_e_w0 = data["eng"][0]["orig"]["kl_sum"]
            n_e_w = data["eng"][0]["orig"]["n"]
            dd0 = delta_from_sums(kl_l_w, n_l_w, kl_e_w, n_e_w) - delta_from_sums(kl_l_w0, n_l_w, kl_e_w0, n_e_w)
            per_w = []
            for w in range(32):
                per_w.append(delta_from_sums(data[lang][w][v]["kl_sum"], data[lang][w]["orig"]["n"],
                                             data["eng"][w][v]["kl_sum"], data["eng"][w]["orig"]["n"])
                             - delta_from_sums(data[lang][w]["orig"]["kl_sum"], data[lang][w]["orig"]["n"],
                                               data["eng"][w]["orig"]["kl_sum"], data["eng"][w]["orig"]["n"]))
            old_val = None
            if old_first_json:
                old_val = old_first_json.get("delta_change", {}).get(lang, {}).get(f"step_alt_s{seed}_u16")
            out[f"{lang}|s{seed}"] = dict(
                lang=lang, seed=seed, delta_change_32w=dd32, delta_change_w0=dd0,
                old_first_w0=old_val, w0_minus_old=(dd0 - old_val) if old_val is not None else None,
                median_window_delta_change=float(np.median(per_w)),
                per_window_delta_change=per_w)
    return out


def compute_32w_effects(root: pathlib.Path):
    out = {}
    for model in ("olmo-2-1b", "qra-1b"):
        data, err = read_new_run(root, model, "ntrex")
        if data is None:
            continue
        oldp = ROOT / "results/2026-12-25_ds/da17" / f"ulp_full_{model}.json"
        oldj = json.loads(oldp.read_text()) if oldp.exists() else None
        item = compute_32w_one(data, model, "ntrex", oldj)
        vals = list(item.values())
        max32 = max(vals, key=lambda x: abs(x["delta_change_32w"]))
        max0 = max(vals, key=lambda x: abs(x["delta_change_w0"]))
        maxmed = max(vals, key=lambda x: abs(x["median_window_delta_change"]))
        max_old_diff = max((abs(x["w0_minus_old"]) for x in vals if x["w0_minus_old"] is not None), default=None)
        out[model] = dict(
            items=item,
            max_abs_delta_change_32w=dict(value=max32["delta_change_32w"], lang=max32["lang"], seed=max32["seed"]),
            max_abs_delta_change_w0=dict(value=max0["delta_change_w0"], lang=max0["lang"], seed=max0["seed"]),
            max_abs_median_window=dict(value=maxmed["median_window_delta_change"], lang=maxmed["lang"], seed=maxmed["seed"]),
            max_abs_w0_minus_old_first=max_old_diff,
        )
    return out


def selftest():
    # ratio delta formula: 4x KL gives 1 bit
    C = np.ones((1, 32))
    assert abs(ratio_delta([4.0] * 32, [1.0] * 32, [1.0] * 32, [1.0] * 32, C)[0] - 1.0) < 1e-12
    assert abs(ratio_delta([1.0] * 32, [1.0] * 32, [1.0] * 32, [1.0] * 32, C)[0]) < 1e-12
    # siblings() arithmetic on synthetic known answer
    D = {"a1": {"ukr": np.full(21, 0.0), "bul": np.full(21, 0.5)},
         "a2": {"ukr": np.full(21, 0.5), "bul": np.full(21, 0.0)}}
    pairs = [("base", "a1", "ukr", ()), ("base", "a2", "bul", ())]
    r = BS.siblings(D, pairs)
    q = next(iter(r.values()))
    assert abs(q["ukr"]["point"] - 0.5) < 1e-12 and abs(q["bul"]["point"] - 0.5) < 1e-12
    assert abs(q["mean"]["point"] - 0.5) < 1e-12
    # gate: matching n/NLL passes, altered n or >1e-4 NLL fails
    old = {("eng", 0): dict(n=10, nfp=100.0, kl=1.0)}
    good = {"eng": {0: {v: dict(n=10, kl_sum=1.0, nll_fp=100.0) for v in VARIANTS}}}
    assert check_new_gate(good, old, "m", "c", ["eng"], [0])["ok"]
    bad_n = {"eng": {0: {v: dict(n=11, kl_sum=1.0, nll_fp=100.0) for v in VARIANTS}}}
    assert not check_new_gate(bad_n, old, "m", "c", ["eng"], [0])["ok"]
    bad_nll = {"eng": {0: {v: dict(n=10, kl_sum=1.0, nll_fp=100.011) for v in VARIANTS}}}
    assert not check_new_gate(bad_nll, old, "m", "c", ["eng"], [0])["ok"]
    # 32-window summary: known constant delta in every window
    data = {l: {w: {v: dict(n=1, kl_sum=1.0 if (l == "eng" or v == "orig") else 4.0, nll_fp=1.0)
                     for v in VARIANTS} for w in range(32)} for l in ("eng", "ukr")}
    oldj = {"delta_change": {"ukr": {"step_alt_s0_u16": 1.0}}}
    res = compute_32w_one(data, "m", "c", oldj)
    x = res["ukr|s0"]
    assert abs(x["delta_change_32w"] - 1.0) < 1e-12 and abs(x["delta_change_w0"] - 1.0) < 1e-12
    assert abs(x["median_window_delta_change"] - 1.0) < 1e-12 and abs(x["w0_minus_old"]) < 1e-12
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", help="directory with <model>/<corpus>/windows_ulp.csv")
    ap.add_argument("--out", default=str(ROOT / "results/2026-12-25_ds/ulp_siblings/analysis.json"))
    ap.add_argument("--gates-only", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return 0
    gate_old = reproduce_cache_siblings()
    print(f"GATE old cache_siblings: ok={gate_old['ok']} max_abs_diff={gate_old['max_abs_diff']:.3e} "
          f"values={gate_old['n_values']}")
    report = dict(gate_old_cache_siblings=dict(ok=gate_old["ok"], max_abs_diff=gate_old["max_abs_diff"],
                                               n_values=gate_old["n_values"],
                                               reproduced=gate_old["reproduced"],
                                               reference=gate_old["reference"]),
                  gate_new_runs={}, effects_withheld=True)
    if not gate_old["ok"]:
        pathlib.Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
        print("GATE FAILED: old cache_siblings not reproduced; effects withheld")
        return 1
    root = pathlib.Path(a.root) if a.root else None
    new_ok = True
    if root is not None:
        expected = [(m, c) for m in M4 for c in ("ntrex", "wmt24pp")] + \
                   [(m, "ntrex") for m in ("olmo-2-1b", "qra-1b")]
        for model, corpus in expected:
            data, err = read_new_run(root, model, corpus)
            if data is None:
                report["gate_new_runs"][f"{model}|{corpus}"] = dict(ok=False, errors=[err])
                new_ok = False
                continue
            langs = ["eng", "ukr", "bul"] if model in M4 else LANGS_CPU
            old = read_old_windows(model, corpus)
            g = check_new_gate(data, old, model, corpus, langs, list(range(32)))
            report["gate_new_runs"][f"{model}|{corpus}"] = g
            print(f"GATE new {model} {corpus}: ok={g['ok']} max_nll_rel={g['max_nll_rel']:.3e} "
                  f"errors={len(g['errors'])}")
            for lang, q in g["kl_orig_new_vs_old"].items():
                print(f"  KL orig {model} {corpus} {lang}: old={q['old_kl_sum']:.9g} "
                      f"new={q['new_kl_sum']:.9g} diff={q['diff']:+.3g}")
            if not g["ok"]:
                new_ok = False
    if a.gates_only or root is None:
        report["effects_withheld"] = True
        pathlib.Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
        return 0 if new_ok else 1
    if not new_ok:
        report["effects_withheld"] = True
        pathlib.Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
        print("GATE FAILED: new runs did not pass; effects withheld")
        return 1
    report["effects_withheld"] = False
    report["siblings_4b"] = compute_4b_effects(root, gate_old["CC"])
    for corpus, d in report["siblings_4b"].items():
        for v, q in d.items():
            print(f"siblings 4b {corpus} {v}: ukr={q['ukr']['point']:+.4f} "
                  f"[{q['ukr']['lo']:+.4f}, {q['ukr']['hi']:+.4f}] "
                  f"bul={q['bul']['point']:+.4f} [{q['bul']['lo']:+.4f}, {q['bul']['hi']:+.4f}] "
                  f"mean={q['mean']['point']:+.4f} [{q['mean']['lo']:+.4f}, {q['mean']['hi']:+.4f}]")
    report["ulp_32w"] = compute_32w_effects(root)
    for model, q in report["ulp_32w"].items():
        print(f"32w {model}: max sum={q['max_abs_delta_change_32w']} "
              f"'w0={q['max_abs_delta_change_w0']} median={q['max_abs_median_window']} "
              f"max|w0-old|={q['max_abs_w0_minus_old_first']}")
    pathlib.Path(a.out).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
