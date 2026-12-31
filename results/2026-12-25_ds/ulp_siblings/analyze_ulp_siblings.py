#!/usr/bin/env python3
"""Gates and analysis for the 32-window ULP perturbation (PLAN §27 @d6223d6e).

Groups have separate gates and separate outputs:
  4b_ntrex    both 4B sibling models, NTREX, all six levels 8..64
  4b_wmt24pp  both 4B sibling models, WMT24++, all six levels
  olmo        OLMo-2-1B, NTREX, u16
  qra         Qra-1b, NTREX, u16
No effect is printed before all gates of its group pass; failure of one group
does not block or open another.  Common old-data gate first: reproduce old
cache_siblings.json from old windows.csv.

4B siblings: delta16 (grid crossing) by BS.delta16 and siblings(); the u16
0.5*log2(KL_lang/KL_eng) sibling effect is printed beside without a verdict.
OLMo/Qra: 0.5*log2 on u16 (same measure as the first test).
No verdicts are printed here.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
import tempfile
import types

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import bits_analyze as A  # noqa: E402
import bits_support as BS  # noqa: E402

VARIANTS = ["orig"] + [f"step_alt_s{i}" for i in range(5)]
LANGS_CPU = ["eng", "ukr", "deu", "pol", "ces", "bul", "tur", "ell"]
LEVELS4 = [8, 11, 16, 23, 32, 64]
SCHEMES4 = [f"u{L}" for L in LEVELS4]
M4 = ("mamaylm-4b", "bggpt-4b")
CACHE_PAIRS = [("mamaylm-4b", "bggpt-4b", "4b"), ("mamaylm-9b", "bggpt-9b", "9b"),
               ("bielik-7b", "leolm-7b", "7b")]
GROUPS = {
    "4b_ntrex": dict(kind="4b", models=list(M4), corpus="ntrex", langs=["eng", "ukr", "bul"], schemes=SCHEMES4),
    "4b_wmt24pp": dict(kind="4b", models=list(M4), corpus="wmt24pp", langs=["eng", "ukr", "bul"], schemes=SCHEMES4),
    "olmo": dict(kind="cpu", models=["olmo-2-1b"], corpus="ntrex", langs=LANGS_CPU, schemes=["u16"]),
    "qra": dict(kind="cpu", models=["qra-1b"], corpus="ntrex", langs=LANGS_CPU, schemes=["u16"]),
}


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


def seed_draws():
    rng = np.random.default_rng(BS.SEED)
    return {"flores": A.draws(rng), "ntrex": A.draws(rng), "wmt24pp": A.draws(rng)}


def reproduce_cache_siblings(CC):
    needed = [m for a, b, _ in CACHE_PAIRS for m in (a, b)]
    mods = {m: A.Model(old_windows_path(m).parent) for m in needed}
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
            if lang == "verdict":
                continue
            for k in ("point", "lo", "hi"):
                if isinstance(q, dict) and k in q:
                    diffs.append(abs(float(got[key][lang][k]) - float(q[k])))
    return dict(max_abs_diff=max(diffs), n_values=len(diffs), reproduced=got,
                reference=ref, ok=max(diffs) <= 1e-9 and len(diffs) > 0)


def old_windows_rows(model: str, corpus: str):
    out = {}
    with open(old_windows_path(model), newline="") as f:
        for r in csv.DictReader(f):
            if r["variant"] != "a" or r.get("partner") or r["corpus"] != corpus:
                continue
            out[(r["lang"], r["scheme"], int(r["window"]))] = dict(
                n=int(float(r["n"])), kl=float(r["kl"]), nfp=float(r["nfp"]))
    return out


def read_new_run(root: pathlib.Path, model: str, corpus: str):
    p = root / model / corpus / "windows_ulp.csv"
    if not p.exists():
        return None, f"missing {p}"
    data = {}
    try:
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                if r["model"] != model or r["corpus"] != corpus:
                    continue
                key = (r["lang"], r["scheme"])
                data.setdefault(key, {}).setdefault(int(r["window"]), {})[r["variant"]] = dict(
                    n=int(float(r["n"])), kl_sum=float(r["kl_sum"]), nll_fp=float(r["nll_fp"]))
    except Exception as e:
        return None, f"bad CSV {p}: {e}"
    return data, None


def check_gate_run(new, old, model, corpus, langs, schemes, windows=range(32), tol=1e-4):
    errs = []
    max_rel = 0.0
    kl_table = {l: {} for l in langs}
    for lang in langs:
        for sch in schemes:
            if (lang, sch) not in new:
                errs.append(f"missing {lang} {sch}")
                continue
            for w in windows:
                if w not in new[(lang, sch)]:
                    errs.append(f"missing {lang} {sch} w{w}")
                    continue
                rows = new[(lang, sch)][w]
                if sorted(rows) != sorted(VARIANTS):
                    errs.append(f"variants incomplete {lang} {sch} w{w}")
                    continue
                o = old.get((lang, sch, w))
                if o is None:
                    errs.append(f"missing old row {lang} {sch} w{w}")
                    continue
                for v, row in rows.items():
                    if row["n"] != o["n"]:
                        errs.append(f"n mismatch {lang} {sch} w{w} {v}: {row['n']} != {o['n']}")
                    rel = abs(row["nll_fp"] - o["nfp"]) / max(abs(o["nfp"]), 1e-12)
                    max_rel = max(max_rel, rel)
                    if not (rel <= tol):
                        errs.append(f"NLL_fp mismatch {lang} {sch} w{w} {v}: rel={rel:.3g}")
            if all(w in new.get((lang, sch), {}) for w in windows) and all((lang, sch, w) in old for w in windows):
                new_sum = sum(new[(lang, sch)][w]["orig"]["kl_sum"] for w in windows)
                old_sum = sum(old[(lang, sch, w)]["kl"] for w in windows)
                kl_table.setdefault(lang, {})[sch] = dict(
                    old_kl_sum=old_sum, new_kl_sum=new_sum, diff=new_sum - old_sum,
                    rel=(new_sum - old_sum) / old_sum if old_sum else None)
    return dict(ok=not errs, errors=errs[:200], n_errors=len(errs),
                max_nll_rel=max_rel, kl_orig_new_vs_old=kl_table)


def ratio_delta(kl_x, n_x, kl_eng, n_eng, C):
    kx = (C @ np.asarray(kl_x, float)) / (C @ np.asarray(n_x, float))
    ke = (C @ np.asarray(kl_eng, float)) / (C @ np.asarray(n_eng, float))
    return 0.5 * np.log2(kx / ke)


def delta16_D(data, corpus, variant, C, models=M4, langs=("ukr", "bul")):
    D = {}
    ext = {}
    for model in models:
        pm = types.SimpleNamespace(S={})
        for lang in ("eng", "ukr", "bul"):
            for sch in SCHEMES4:
                if (lang, sch) not in data[model]:
                    continue
                arr = np.zeros((len(A.SUMS), 32))
                for w in range(32):
                    row = data[model][(lang, sch)][w][variant]
                    arr[A.SUMS.index("n"), w] = row["n"]
                    arr[A.SUMS.index("kl"), w] = row["kl_sum"]
                pm.S[(corpus, "a", lang, "", sch)] = arr
        D[model] = {}
        ext[model] = {}
        for lang in langs:
            d, ex = BS.delta16(pm, corpus, lang, C)
            D[model][lang] = d
            ext[model][lang] = bool(ex)
    return D, ext


def ratio_u16_D(data, corpus, variant, C, models=M4, langs=("ukr", "bul")):
    D = {}
    for model in models:
        D[model] = {}
        eng = [data[model][("eng", "u16")][w][variant] for w in range(32)]
        kl_e = [x["kl_sum"] for x in eng]
        n_e = [x["n"] for x in eng]
        for lang in langs:
            rows = [data[model][(lang, "u16")][w][variant] for w in range(32)]
            D[model][lang] = ratio_delta([x["kl_sum"] for x in rows], [x["n"] for x in rows], kl_e, n_e, C)
    return D


def _siblings_from_D(D, pairs4):
    sib = BS.siblings(D, pairs4)
    key = next(k for k in sib if k.startswith("mamaylm-4b (ukr) / bggpt-4b (bul)"))
    return sib[key]


def compute_4b_effects(data, corpus, CC):
    C = CC[corpus]
    pairs4 = [("gemma-3-4b-it", "mamaylm-4b", "ukr", ()),
              ("gemma-3-4b-it", "bggpt-4b", "bul", ())]
    out = {"delta16": {}, "ratio_u16": {}}
    for v in VARIANTS:
        D16, ext16 = delta16_D(data, corpus, v, C)
        out["delta16"][v] = {**_siblings_from_D(D16, pairs4), "extrapolated": ext16}
        out["ratio_u16"][v] = _siblings_from_D(ratio_u16_D(data, corpus, v, C), pairs4)
    return out


def delta_from_sums(kl_lang, n_lang, kl_eng, n_eng):
    return 0.5 * math.log2((kl_lang / n_lang) / (kl_eng / n_eng))


def compute_32w_one(data, model, corpus, old_first_json):
    out = {}
    for lang in LANGS_CPU:
        if lang == "eng" or (lang, "u16") not in data:
            continue
        for seed in range(5):
            v = f"step_alt_s{seed}"
            def row(w, var, l=lang):
                return data[(l, "u16")][w][var]
            def erow(w, var):
                return data[("eng", "u16")][w][var]
            kl_l = sum(row(w, v)["kl_sum"] for w in range(32))
            kl_l0 = sum(row(w, "orig")["kl_sum"] for w in range(32))
            n_l = sum(row(w, "orig")["n"] for w in range(32))
            kl_e = sum(erow(w, v)["kl_sum"] for w in range(32))
            kl_e0 = sum(erow(w, "orig")["kl_sum"] for w in range(32))
            n_e = sum(erow(w, "orig")["n"] for w in range(32))
            dd32 = delta_from_sums(kl_l, n_l, kl_e, n_e) - delta_from_sums(kl_l0, n_l, kl_e0, n_e)
            kl_l_w, kl_l_w0 = row(0, v)["kl_sum"], row(0, "orig")["kl_sum"]
            n_l_w = row(0, "orig")["n"]
            kl_e_w, kl_e_w0 = erow(0, v)["kl_sum"], erow(0, "orig")["kl_sum"]
            n_e_w = erow(0, "orig")["n"]
            dd0 = delta_from_sums(kl_l_w, n_l_w, kl_e_w, n_e_w) - delta_from_sums(kl_l_w0, n_l_w, kl_e_w0, n_e_w)
            per_w = []
            for w in range(32):
                per_w.append(delta_from_sums(row(w, v)["kl_sum"], row(w, "orig")["n"],
                                             erow(w, v)["kl_sum"], erow(w, "orig")["n"])
                             - delta_from_sums(row(w, "orig")["kl_sum"], row(w, "orig")["n"],
                                               erow(w, "orig")["kl_sum"], erow(w, "orig")["n"]))
            old_val = None
            if old_first_json:
                old_val = old_first_json.get("delta_change", {}).get(lang, {}).get(f"step_alt_s{seed}_u16")
            out[f"{lang}|s{seed}"] = dict(
                lang=lang, seed=seed, delta_change_32w=dd32, delta_change_w0=dd0,
                old_first_w0=old_val, w0_minus_old=(dd0 - old_val) if old_val is not None else None,
                median_window_delta_change=float(np.median(per_w)),
                per_window_delta_change=per_w)
    return out


def compute_32w_effect(data, model):
    oldp = ROOT / "results/2026-12-25_ds/da17" / f"ulp_full_{model}.json"
    oldj = json.loads(oldp.read_text()) if oldp.exists() else None
    item = compute_32w_one(data, model, "ntrex", oldj)
    vals = list(item.values())
    max32 = max(vals, key=lambda x: abs(x["delta_change_32w"]))
    max0 = max(vals, key=lambda x: abs(x["delta_change_w0"]))
    maxmed = max(vals, key=lambda x: abs(x["median_window_delta_change"]))
    return dict(
        items=item,
        max_abs_delta_change_32w=dict(value=max32["delta_change_32w"], lang=max32["lang"], seed=max32["seed"]),
        max_abs_delta_change_w0=dict(value=max0["delta_change_w0"], lang=max0["lang"], seed=max0["seed"]),
        max_abs_median_window=dict(value=maxmed["median_window_delta_change"], lang=maxmed["lang"], seed=maxmed["seed"]),
        max_abs_w0_minus_old_first=max((abs(x["w0_minus_old"]) for x in vals
                                        if x["w0_minus_old"] is not None), default=None),
    )


def write_old_as_new(root: pathlib.Path, model: str, corpus: str):
    d = root / model / corpus
    d.mkdir(parents=True, exist_ok=True)
    old = old_windows_rows(model, corpus)
    fields = ["model", "corpus", "lang", "scheme", "window", "variant", "n", "kl_sum", "nll_fp"]
    with open(d / "windows_ulp.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        for lang in ("eng", "ukr", "bul"):
            for sch in SCHEMES4:
                for wi in range(32):
                    o = old[(lang, sch, wi)]
                    for v in VARIANTS:
                        w.writerow(dict(model=model, corpus=corpus, lang=lang, scheme=sch,
                                        window=wi, variant=v, n=o["n"], kl_sum=o["kl"], nll_fp=o["nfp"]))


def selftest():
    CC = seed_draws()
    C = np.ones((1, 32))
    assert abs(ratio_delta([4.0] * 32, [1.0] * 32, [1.0] * 32, [1.0] * 32, C)[0] - 1.0) < 1e-12
    D = {"a1": {"ukr": np.full(21, 0.0), "bul": np.full(21, 0.5)},
         "a2": {"ukr": np.full(21, 0.5), "bul": np.full(21, 0.0)}}
    r = BS.siblings(D, [("base", "a1", "ukr", ()), ("base", "a2", "bul", ())])
    q = next(iter(r.values()))
    assert abs(q["mean"]["point"] - 0.5) < 1e-12
    old = {("eng", "u16", 0): dict(n=10, nfp=100.0, kl=1.0)}
    good = {("eng", "u16"): {0: {v: dict(n=10, kl_sum=1.0, nll_fp=100.0) for v in VARIANTS}}}
    assert check_gate_run(good, old, "m", "c", ["eng"], ["u16"], [0])["ok"]
    bad_n = {("eng", "u16"): {0: {v: dict(n=11, kl_sum=1.0, nll_fp=100.0) for v in VARIANTS}}}
    assert not check_gate_run(bad_n, old, "m", "c", ["eng"], ["u16"], [0])["ok"]
    bad_nll = {("eng", "u16"): {0: {v: dict(n=10, kl_sum=1.0, nll_fp=100.011) for v in VARIANTS}}}
    assert not check_gate_run(bad_nll, old, "m", "c", ["eng"], ["u16"], [0])["ok"]
    # orig from old windows.csv through the new analysis path -> old cache_siblings
    with tempfile.TemporaryDirectory() as td:
        root = pathlib.Path(td)
        for model in M4:
            write_old_as_new(root, model, "ntrex")
        data = {m: read_new_run(root, m, "ntrex")[0] for m in M4}
        eff = compute_4b_effects(data, "ntrex", CC)["delta16"]["orig"]
        ref = json.loads((ROOT / "results/2026-12-22_support/cache_siblings.json").read_text())["4b ntrex"]
        for k in ("point", "lo", "hi"):
            assert abs(eff["mean"][k] - ref["mean"][k]) < 1e-12, (k, eff["mean"][k], ref["mean"][k])
        assert abs(eff["mean"]["point"] - 0.24537611132109016) < 1e-12
    # 32-window summary: known constant delta in every window
    data = {(l, "u16"): {w: {v: dict(n=1, kl_sum=1.0 if (l == "eng" or v == "orig") else 4.0, nll_fp=1.0)
                                 for v in VARIANTS} for w in range(32)} for l in ("eng", "ukr")}
    res = compute_32w_one(data, "m", "ntrex", {"delta_change": {"ukr": {"step_alt_s0_u16": 1.0}}})
    x = res["ukr|s0"]
    assert abs(x["delta_change_32w"] - 1.0) < 1e-12 and abs(x["delta_change_w0"] - 1.0) < 1e-12
    assert abs(x["median_window_delta_change"] - 1.0) < 1e-12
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
    CC = seed_draws()
    gate_old = reproduce_cache_siblings(CC)
    print(f"GATE old cache_siblings: ok={gate_old['ok']} max_abs_diff={gate_old['max_abs_diff']:.3e} "
          f"values={gate_old['n_values']}")
    report = dict(gate_old_cache_siblings=dict(ok=gate_old["ok"], max_abs_diff=gate_old["max_abs_diff"],
                                               n_values=gate_old["n_values"],
                                               reproduced=gate_old["reproduced"],
                                               reference=gate_old["reference"]),
                  groups={})
    if not gate_old["ok"]:
        pathlib.Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
        print("GATE FAILED: old cache_siblings not reproduced; all effects withheld")
        return 1
    root = pathlib.Path(a.root) if a.root else None
    all_data = {}
    for gname, g in (GROUPS.items() if root is not None else []):
        gate_models = {}
        data_by_model = {}
        group_ok = True
        for model in g["models"]:
            data, err = read_new_run(root, model, g["corpus"])
            if data is None:
                gate_models[model] = dict(ok=False, errors=[err])
                group_ok = False
                continue
            data_by_model[model] = data
            old = old_windows_rows(model, g["corpus"])
            gm = check_gate_run(data, old, model, g["corpus"], g["langs"], g["schemes"])
            gate_models[model] = gm
            print(f"GATE {gname} {model}: ok={gm['ok']} max_nll_rel={gm['max_nll_rel']:.3e} "
                  f"errors={gm['n_errors']}")
            for lang, q in gm["kl_orig_new_vs_old"].items():
                if "u16" in q:
                    z = q["u16"]
                    print(f"  KL orig {model} {g['corpus']} {lang} u16: old={z['old_kl_sum']:.9g} "
                          f"new={z['new_kl_sum']:.9g} diff={z['diff']:+.3g}")
            if not gm["ok"]:
                group_ok = False
                for e in gm["errors"][:5]:
                    print("   error:", e)
        all_data[gname] = data_by_model
        report["groups"][gname] = dict(gate=dict(ok=group_ok, models=gate_models),
                                       effects_withheld=True, effects=None)
    if a.gates_only or root is None:
        pathlib.Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
        return 0
    for gname, g in GROUPS.items():
        if not report["groups"][gname]["gate"]["ok"]:
            print(f"GATE FAILED group {gname}: effects withheld")
            continue
        if g["kind"] == "4b":
            eff = compute_4b_effects(all_data[gname], g["corpus"], CC)
            for v in VARIANTS:
                q = eff["delta16"][v]
                r = eff["ratio_u16"][v]
                print(f"siblings 4b {g['corpus']} delta16 {v}: "
                      f"ukr={q['ukr']['point']:+.4f} [{q['ukr']['lo']:+.4f}, {q['ukr']['hi']:+.4f}] "
                      f"bul={q['bul']['point']:+.4f} [{q['bul']['lo']:+.4f}, {q['bul']['hi']:+.4f}] "
                      f"mean={q['mean']['point']:+.4f} [{q['mean']['lo']:+.4f}, {q['mean']['hi']:+.4f}]")
                print(f"  beside (0.5*log2 u16, no verdict) {v}: "
                      f"ukr={r['ukr']['point']:+.4f} [{r['ukr']['lo']:+.4f}, {r['ukr']['hi']:+.4f}] "
                      f"bul={r['bul']['point']:+.4f} [{r['bul']['lo']:+.4f}, {r['bul']['hi']:+.4f}] "
                      f"mean={r['mean']['point']:+.4f} [{r['mean']['lo']:+.4f}, {r['mean']['hi']:+.4f}]")
            report["groups"][gname].update(effects_withheld=False, effects=eff)
        else:
            model = g["models"][0]
            eff = compute_32w_effect(all_data[gname][model], model)
            print(f"32w {model}: max sum={eff['max_abs_delta_change_32w']} "
                  f"w0={eff['max_abs_delta_change_w0']} median={eff['max_abs_median_window']} "
                  f"max|w0-old|={eff['max_abs_w0_minus_old_first']}")
            report["groups"][gname].update(effects_withheld=False, effects=eff)
    pathlib.Path(a.out).write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
