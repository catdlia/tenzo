#!/usr/bin/env python3
"""Two descriptive tables from archived ready data (core ds_core_70, 01.01 20:45).

(a) confidence correction: subtract 0.5*log2((1-p2_X)/(1-p2_EN)) from each language delta;
    sibling effect = mean of the two taught languages, before and after, 95% window bootstrap
    (10,000 draws, seed 0).  Measure: crossing delta16 (bits_support/bits_da16), per-token KL curve.
(b) KL in nats at 4 and 3 bits (16 and 8 levels), averaged over 32 windows: both siblings
    and the base, both taught languages and English; per token and same text (KL sum per 100
    English tokens of uncompressed text); cache and weights.

All data are read from the pinned git commits via `git show`; nothing is re-measured.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import bits_da16 as D16  # noqa: E402

B, SEED = 10000, 0
LEVELS = (8, 11, 16, 23, 32, 64)
BITS_COMMIT = "817032ca"
DA20_COMMIT = "63f12980"
DA21_COMMIT = "f3c836d6"
DA16_COMMIT = "4c92d71e"
OUT_DIR = pathlib.Path(__file__).resolve().parent
C = D16.windows_draws(32, B, seed=SEED)
_SHOW_CACHE = {}


def git_show(commit: str, path: str):
    key = (commit, path)
    if key in _SHOW_CACHE:
        return _SHOW_CACHE[key]
    p = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        _SHOW_CACHE[key] = None
        return None
    _SHOW_CACHE[key] = p.stdout
    return p.stdout


def ci(arr):
    a = np.asarray(arr, float)
    good = a[1:][np.isfinite(a[1:])]
    return float(a[0]), float(np.percentile(good, 2.5)), float(np.percentile(good, 97.5))


def fmt(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "немає даних"
    return f"{float(x):.12g}"


def _old_base(model: str, prefix: str = "results/2026-12-22"):
    for base in (f"{prefix}_support/data", f"{prefix}_bits/data"):
        for suf in (".legacy32", ".fp32"):
            path = f"{base}/{model}{suf}"
            if git_show(BITS_COMMIT, f"{path}/windows.csv") is not None:
                return path
    return None


def _raw_p2(base: str, corpus: str, lang: str):
    txt = git_show(BITS_COMMIT, f"{base}/{corpus}_{lang}.csv")
    if txt is None:
        return None
    rows = list(csv.DictReader(io.StringIO(txt)))
    fp = {int(r["window"]): r for r in rows if r.get("scheme") == "fp"}
    if len(fp) != 32:
        return None
    return (np.array([float(fp[w]["p2_sum"]) for w in range(32)]),
            np.array([float(fp[w]["n"]) for w in range(32)]))


def load_old_cache(model: str, corpus: str, langs, p2_override: str | None = None):
    base = _old_base(model)
    if base is None:
        return None
    txt = git_show(BITS_COMMIT, f"{base}/windows.csv")
    rows = list(csv.DictReader(io.StringIO(txt)))
    out = {}
    for lang in langs:
        out[lang] = {}
        for L in LEVELS:
            sch = f"u{L}"
            d = {int(r["window"]): (float(r["n"]), float(r.get("kl", r.get("kl_sum"))))
                 for r in rows if r.get("variant", "a") == "a" and not r.get("partner", "")
                 and r["corpus"] == corpus and r["lang"] == lang and r["scheme"] == sch}
            if len(d) != 32:
                return None
            out[lang][sch] = dict(n=np.array([d[w][0] for w in range(32)]),
                                  kl=np.array([d[w][1] for w in range(32)]), p2=None)
    p2_meta = None
    if p2_override == "weights":
        wq = load_old_wq(model, langs, "wq_da13")
        if wq is not None:
            for lang in langs:
                for L in LEVELS:
                    sch = f"u{L}"
                    out[lang][sch]["p2"] = wq[lang][f"w{L}"]["p2"]
            p2_meta = ("weight_files_wq_da13_p2_sum (per window)", False)
    if p2_meta is None:
        ts_txt = git_show(BITS_COMMIT, f"{base}/tokens_summary.csv")
        ts = {}
        if ts_txt is not None:
            for r in csv.DictReader(io.StringIO(ts_txt)):
                if r["corpus"] == corpus and r["lang"] in langs:
                    ts[r["lang"]] = float(r["p2_mean"])
        if all(l in ts for l in langs):
            for lang in langs:
                for L in LEVELS:
                    sch = f"u{L}"
                    out[lang][sch]["p2"] = ts[lang] * out[lang][sch]["n"]
            p2_meta = ("tokens_summary p2_mean (constant per language/corpus)", True)
        else:
            raw_ok = True
            for lang in langs:
                r = _raw_p2(base, corpus, lang)
                if r is None:
                    raw_ok = False
                    break
                p2sum, nfp = r
                for L in LEVELS:
                    out[lang][f"u{L}"]["p2"] = p2sum
            if raw_ok:
                p2_meta = ("raw_cache_fp_p2_sum (per window)", False)
    if p2_meta is not None:
        out["_p2_source"], out["_p2_constant"] = p2_meta
    else:
        out["_p2_source"], out["_p2_constant"] = ("немає даних", None)
    return out


def load_old_wq(model: str, langs, which: str):
    base = f"results/2026-12-22_support/{which}/{model}.legacy32"
    out = {}
    for lang in langs:
        txt = git_show(BITS_COMMIT, f"{base}/ntrexwq_{lang}.csv")
        if txt is None:
            return None
        rows = list(csv.DictReader(io.StringIO(txt)))
        out[lang] = {}
        for L in LEVELS:
            sch = f"w{L}"
            d = {int(r["window"]): (float(r["n"]), float(r["kl_sum"]), float(r["p2_sum"]))
                 for r in rows if r["scheme"] == sch}
            if len(d) != 32:
                return None
            out[lang][sch] = dict(n=np.array([d[w][0] for w in range(32)]),
                                  kl=np.array([d[w][1] for w in range(32)]),
                                  p2=np.array([d[w][2] for w in range(32)]))
    out["_p2_source"] = "wq_p2_sum (per window)"
    out["_p2_constant"] = False
    return out


def load_new_windows(commit: str, path: str, prefix: str, corpus_filter: str, langs):
    txt = git_show(commit, f"{path}/windows.csv")
    if txt is None:
        return None
    rows = list(csv.DictReader(io.StringIO(txt)))
    out = {}
    for lang in langs:
        out[lang] = {}
        for L in LEVELS:
            sch = f"{prefix}{L}"
            d = {int(r["window"]): (float(r["n"]), float(r["kl_sum"]))
                 for r in rows if r["corpus"] == corpus_filter and r["lang"] == lang and r["scheme"] == sch}
            if len(d) != 32:
                return None
            out[lang][sch] = dict(n=np.array([d[w][0] for w in range(32)]),
                                  kl=np.array([d[w][1] for w in range(32)]), p2=None)
        rfp = {int(r["window"]): r for r in rows
               if r["corpus"] == corpus_filter and r["lang"] == lang and r["scheme"] == "fp"}
        if len(rfp) == 32:
            p2 = np.array([float(rfp[w]["p2_sum"]) for w in range(32)])
            for L in LEVELS:
                out[lang][f"{prefix}{L}"]["p2"] = p2
        else:
            # weights files may carry p2_sum on each scheme row; use w16
            rw = {int(r["window"]): r for r in rows
                  if r["corpus"] == corpus_filter and r["lang"] == lang and r["scheme"] == f"{prefix}16"}
            if len(rw) == 32:
                p2 = np.array([float(rw[w]["p2_sum"]) for w in range(32)])
                for L in LEVELS:
                    out[lang][f"{prefix}{L}"]["p2"] = p2
    out["_p2_source"] = "windows.csv p2_sum (per window)"
    out["_p2_constant"] = False
    return out


def delta_boot(w, lang, prefix="u"):
    en = w["eng"][f"{prefix}16"]
    target = (C @ en["kl"]) / (C @ en["n"])
    curves = {L: (C @ w[lang][f"{prefix}{L}"]["kl"]) / (C @ w[lang][f"{prefix}{L}"]["n"])
              for L in LEVELS}
    return D16.delta_from_curves(curves, target, levels=LEVELS, clip=(-1.0, 2.0))


def noise_boot(w, lang, prefix="u"):
    dl = w[lang][f"{prefix}16"]
    de = w["eng"][f"{prefix}16"]
    pl = (C @ dl["p2"]) / (C @ dl["n"])
    pe = (C @ de["p2"]) / (C @ de["n"])
    return 0.5 * np.log2((1.0 - pl) / np.maximum(1.0 - pe, 1e-12))


def pair_effect(w1, w2, lA, lB, prefix="u", corrected=False):
    d1 = {l: delta_boot(w1, l, prefix) for l in ("eng", lA, lB)}
    d2 = {l: delta_boot(w2, l, prefix) for l in ("eng", lA, lB)}
    if corrected:
        d1 = {l: d1[l] - noise_boot(w1, l, prefix) for l in d1}
        d2 = {l: d2[l] - noise_boot(w2, l, prefix) for l in d2}
    eA = d2[lA] - d1[lA]
    eB = d1[lB] - d2[lB]
    return 0.5 * (eA + eB)


PAIRS = [
    dict(id="4b", label="4B: MamayLM-4B (ukr) / BgGPT-4B (bul)", base="gemma-3-4b-it",
         A=("mamaylm-4b", "ukr"), B=("bggpt-4b", "bul"), source="old", wq="wq_siblings"),
    dict(id="9b", label="9B: MamayLM-9B (ukr) / BgGPT-9B (bul)", base="gemma-2-9b-it",
         A=("mamaylm-9b", "ukr"), B=("bggpt-9b", "bul"), source="old", wq="wq_siblings"),
    dict(id="mistral-leolm", label="Mistral-7B: Bielik-7B (pol) / LeoLM-7B (deu)", base="mistral-7b",
         A=("bielik-7b", "pol"), B=("leolm-7b", "deu"), source="old", wq="wq_siblings"),
    dict(id="mistral-occiglot", label="Mistral-7B: Bielik-7B (pol) / Occiglot-7B (deu)", base="mistral-7b",
         A=("bielik-7b", "pol"), B=("occiglot-7b", "deu"), source="old", wq="wq_siblings"),
    dict(id="llama2", label="Llama-2-7B: Qra-7B (pol) / LeoLM-Llama2-7B (deu)", base="llama-2-7b",
         A=("qra-7b", "pol"), B=("leolm-llama2-7b", "deu"), source="old", wq="wq_da13"),
    dict(id="da20", label="Llama-3.1-8B siblings (cache only): PLLuM-8B (pol) / Krikri-8B (ell)", base="llama-3.1-8b",
         A=("pllum-8b", "pol"), B=("krikri-8b", "ell"), source="da20", wq=None),
    dict(id="da21", label="Qwen3-8B CoT-SFT siblings (cache only): DE (deu) / FR (fra)", base="qwen3-8b",
         A=("qwen3-8b-de", "deu"), B=("qwen3-8b-fr", "fra"), source="da21", wq=None),
]
DA16_PAIR = dict(id="da16", label="Own controlled training: UK-1/UK-2 (ukr) vs BG-1/BG-2 (bul), base Llama-3.2-1B",
                 base="llama-3.2-1b", A=("UK-1,UK-2", "ukr"), B=("BG-1,BG-2", "bul"), source="da16", wq="da16")


def load_model_cache(pair, model, corpus, langs):
    if pair["source"] == "old":
        p2_override = "weights" if (pair["id"] == "llama2" and corpus == "ntrex") else None
        return load_old_cache(model, corpus, langs, p2_override=p2_override)
    if pair["source"] == "da20":
        return load_new_windows(DA20_COMMIT, f"results/2026-12-24_agy/da20/{model}", "u", corpus, langs)
    if pair["source"] == "da21":
        return load_new_windows(DA21_COMMIT, f"results/2026-12-24_agy/da21/{model}", "u", corpus, langs)
    if pair["source"] == "da16":
        base = "results/2026-12-22_req/core_da16/measure/main"
        path = f"{base}/{model}" if corpus in ("ntrex", "wmt24pp") else None
        return load_new_windows(DA16_COMMIT, path, "u", corpus, langs) if path else None
    return None


def load_model_weights(pair, model, langs):
    if pair["wq"] is None:
        return None
    if pair["wq"] == "da16":
        base = "results/2026-12-22_req/core_da16/measure/main"
        return load_new_windows(DA16_COMMIT, f"{base}/{model}_wq", "w", "ntrexwq", langs)
    return load_old_wq(model, langs, pair["wq"])


def controls():
    out = {}
    expected = {"4b": 0.147, "9b": 0.375, "mistral-leolm": 0.773}
    for pid in ("4b", "9b", "mistral-leolm"):
        p = next(x for x in PAIRS if x["id"] == pid)
        lA, lB = p["A"][1], p["B"][1]
        langs = ["eng", lA, lB]
        wA = load_old_cache(p["A"][0], "ntrex", langs)
        wB = load_old_cache(p["B"][0], "ntrex", langs)
        before = pair_effect(wA, wB, lA, lB)
        after = pair_effect(wA, wB, lA, lB, corrected=True)
        bp, bl, bh = ci(before)
        ap, al, ah = ci(after)
        out[pid] = dict(measure="delta16 crossing per-token", corpus="ntrex", domain="cache",
                        before=dict(point=bp, lo=bl, hi=bh),
                        after=dict(point=ap, lo=al, hi=ah),
                        expected_rounded=expected[pid], matches_rounded=(round(ap, 3) == expected[pid]))
    return out


def table_a_rows(ctl):
    rows = []
    for p in PAIRS + [DA16_PAIR]:
        pid = p["id"]
        for domain, corpus in (("cache", "ntrex"), ("cache", "wmt24pp"), ("weights", "ntrex")):
            row = dict(pair_id=pid, pair_label=p["label"], base_model=p["base"],
                       model_A=p["A"][0], model_B=p["B"][0], taught_A=p["A"][1], taught_B=p["B"][1],
                       domain=domain, corpus=corpus,
                       measure="delta16 crossing per-token KL curve (target EN L=16)",
                       p2_source="немає даних", p2_constant="",
                       effect_before="", lo_before="", hi_before="",
                       effect_after="", lo_after="", hi_after="", note="")
            lA, lB = p["A"][1], p["B"][1]
            langs = ["eng", lA, lB]
            if domain == "cache":
                if pid == "da16":
                    names = ["base", "UK-1", "UK-2", "BG-1", "BG-2"]
                    w = {n: load_model_cache(p, n, corpus, ["eng", "ukr", "bul"]) for n in names}
                else:
                    w = {n: load_model_cache(p, n, corpus, langs) for n in (p["A"][0], p["B"][0])}
                if any(v is None for v in w.values()):
                    row["note"] = "немає даних: відсутній один із прогонів"
                    rows.append(row)
                    continue
                srcs = {v["_p2_source"] for v in w.values() if "_p2_source" in v}
                consts = {v["_p2_constant"] for v in w.values() if "_p2_constant" in v}
                row["p2_source"] = "; ".join(sorted(srcs))
                row["p2_constant"] = str(all(x is True for x in consts)).lower() if consts else "false"
                if any(v[lA][f"u16"].get("p2") is None for v in w.values()):
                    row["note"] = "немає даних Σp² для поправки"
                    rows.append(row)
                    continue
                try:
                    if pid == "da16":
                        ww = w
                        def calc(corr):
                            d = {}
                            for name, x in ww.items():
                                d[name] = {l: delta_boot(x, l, "u") for l in ("eng", "ukr", "bul")}
                                if corr:
                                    d[name] = {l: d[name][l] - noise_boot(x, l, "u") for l in d[name]}
                            eu, eb = [], []
                            for i in (1, 2):
                                for j in (1, 2):
                                    eu.append(d[f"BG-{j}"]["ukr"] - d[f"UK-{i}"]["ukr"])
                                    eb.append(d[f"UK-{i}"]["bul"] - d[f"BG-{j}"]["bul"])
                            return 0.5 * (np.mean(eu, 0) + np.mean(eb, 0))
                        before, after = calc(False), calc(True)
                        row["note"] = "effect E = mean of two taught languages over 4 UK/BG contrasts"
                    else:
                        wA, wB = w[p["A"][0]], w[p["B"][0]]
                        before = pair_effect(wA, wB, lA, lB)
                        after = pair_effect(wA, wB, lA, lB, corrected=True)
                    bp, bl, bh = ci(before)
                    ap, al, ah = ci(after)
                    row.update(effect_before=fmt(bp), lo_before=fmt(bl), hi_before=fmt(bh),
                               effect_after=fmt(ap), lo_after=fmt(al), hi_after=fmt(ah))
                except Exception as e:
                    row["note"] = f"немає даних: {e}"
                if pid == "llama2" and corpus == "ntrex":
                    row["note"] = (row["note"] + "; " if row["note"] else "") + \
                        "Σp² per window from weight files wq_da13 (as instructed)"
                if pid == "da20":
                    row["note"] = (row["note"] + "; " if row["note"] else "") + \
                        "Krikri has a different tokenizer: per-token Σp² not directly comparable"
                if pid == "mistral-occiglot":
                    row["note"] = (row["note"] + "; " if row["note"] else "") + \
                        "Occiglot cache Σp² from raw cache fp files (no tokens_summary)"
            else:
                if p["wq"] is None:
                    row["note"] = "немає даних: ваги для цієї пари не міряли"
                    rows.append(row)
                    continue
                if pid == "da16":
                    names = ["base", "UK-1", "UK-2", "BG-1", "BG-2"]
                    w = {n: load_model_weights(p, n, ["eng", "ukr", "bul"]) for n in names}
                else:
                    w = {n: load_model_weights(p, n, langs) for n in (p["A"][0], p["B"][0])}
                if any(v is None for v in w.values()):
                    row["note"] = "немає даних: ваги для цієї пари відсутні"
                    rows.append(row)
                    continue
                srcs = {v["_p2_source"] for v in w.values() if "_p2_source" in v}
                consts = {v["_p2_constant"] for v in w.values() if "_p2_constant" in v}
                row["p2_source"] = "; ".join(sorted(srcs))
                row["p2_constant"] = str(all(x is True for x in consts)).lower() if consts else "false"
                if pid == "da16":
                    def calcw(corr):
                        d = {}
                        for name, x in w.items():
                            d[name] = {l: delta_boot(x, l, "w") for l in ("eng", "ukr", "bul")}
                            if corr:
                                d[name] = {l: d[name][l] - noise_boot(x, l, "w") for l in d[name]}
                        eu, eb = [], []
                        for i in (1, 2):
                            for j in (1, 2):
                                eu.append(d[f"BG-{j}"]["ukr"] - d[f"UK-{i}"]["ukr"])
                                eb.append(d[f"UK-{i}"]["bul"] - d[f"BG-{j}"]["bul"])
                        return 0.5 * (np.mean(eu, 0) + np.mean(eb, 0))
                    before, after = calcw(False), calcw(True)
                    row["note"] = "effect E = mean of two taught languages over 4 UK/BG contrasts"
                else:
                    wA, wB = w[p["A"][0]], w[p["B"][0]]
                    before = pair_effect(wA, wB, lA, lB, prefix="w")
                    after = pair_effect(wA, wB, lA, lB, prefix="w", corrected=True)
                bp, bl, bh = ci(before)
                ap, al, ah = ci(after)
                row.update(effect_before=fmt(bp), lo_before=fmt(bl), hi_before=fmt(bh),
                           effect_after=fmt(ap), lo_after=fmt(al), hi_after=fmt(ah))
            rows.append(row)
    return rows


def build_table_b():
    rows = []
    for p in PAIRS + [DA16_PAIR]:
        pid = p["id"]
        lA, lB = p["A"][1], p["B"][1]
        if pid == "da16":
            model_roles = [("base", "base"), ("UK-1", "taught_ukr_seed1"), ("UK-2", "taught_ukr_seed2"),
                           ("BG-1", "taught_bul_seed1"), ("BG-2", "taught_bul_seed2")]
        else:
            model_roles = [(p["A"][0], "sibling_A"), (p["B"][0], "sibling_B"), (p["base"], "base")]
        lang_roles = [(lA, "taught_A"), (lB, "taught_B"), ("eng", "eng")]
        langs = ["eng", lA, lB]
        for domain, corpora, prefix in (("cache", ("ntrex", "wmt24pp"), "u"),
                                        ("weights", ("ntrex",), "w")):
            for corpus in corpora:
                loaded = {}
                for model, _ in model_roles:
                    if domain == "cache":
                        loaded[model] = load_model_cache(p, model, corpus, langs)
                    else:
                        loaded[model] = load_model_weights(p, model, langs) if p["wq"] is not None else None
                for levels, bits in ((16, 4), (8, 3)):
                    sch = f"{prefix}{levels}"
                    for model, role in model_roles:
                        w = loaded.get(model)
                        for lang, lrole in lang_roles:
                            note = ""
                            if pid == "da20" and lang != "eng" and domain == "cache":
                                pass
                            if pid == "da20":
                                note = "Krikri tokenizer differs" if model == "krikri-8b" else ""
                            if w is None or lang not in w or sch not in w[lang] or w[lang][sch].get("kl") is None:
                                pt = st = "немає даних"
                                if domain == "weights" and p["wq"] is None:
                                    note = "немає даних: ваги для цієї пари не міряли"
                                elif domain == "weights":
                                    note = (note + "; " if note else "") + "немає даних для цієї моделі/домену"
                            else:
                                d = w[lang][sch]
                                nsum = float(d["n"].sum())
                                ksum = float(d["kl"].sum())
                                pt = ksum / nsum if nsum > 0 else "немає даних"
                                eng_n = float(w["eng"][sch]["n"].sum()) if "eng" in w and sch in w["eng"] else 0.0
                                st = 100.0 * ksum / eng_n if eng_n > 0 else "немає даних"
                            rows.append(dict(pair_id=pid, pair_label=p["label"], base_model=p["base"],
                                             domain=domain, corpus=corpus, bits=bits, levels=levels,
                                             model=model, model_role=role, language=lang,
                                             language_role=lrole,
                                             kl_per_token_nats=fmt(pt) if pt != "немає даних" else pt,
                                             kl_per_100_en_tokens_nats=fmt(st) if st != "немає даних" else st,
                                             note=note))
    return rows


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main():
    ctl = controls()
    (OUT_DIR / "controls.json").write_text(json.dumps(ctl, ensure_ascii=False, indent=1) + "\n")
    print("controls:")
    for k, v in ctl.items():
        print(" ", k, "before", v["before"], "after", v["after"], "expected", v["expected_rounded"],
              "OK" if v["matches_rounded"] else "MISMATCH")
    if not all(v["matches_rounded"] for v in ctl.values()):
        print("CONTROL MISMATCH: stopping, tables not written")
        return 1
    a = table_a_rows(ctl)
    fields_a = ["pair_id", "pair_label", "base_model", "model_A", "model_B", "taught_A", "taught_B",
                "domain", "corpus", "measure", "p2_source", "p2_constant",
                "effect_before", "lo_before", "hi_before", "effect_after", "lo_after", "hi_after", "note"]
    write_csv(OUT_DIR / "table_a_confidence_adjustment.csv", a, fields_a)
    b = build_table_b()
    fields_b = ["pair_id", "pair_label", "base_model", "domain", "corpus", "bits", "levels",
                "model", "model_role", "language", "language_role",
                "kl_per_token_nats", "kl_per_100_en_tokens_nats", "note"]
    write_csv(OUT_DIR / "table_b_kl_nats.csv", b, fields_b)
    print("wrote", len(a), "rows table_a,", len(b), "rows table_b")
    return 0


if __name__ == "__main__":
    sys.exit(main())
