#!/usr/bin/env python3
"""Descriptive study: KL change vs NLL harm (PLAN §27, 31.12 11:40).

Reads only the ready committed windows.csv files of pool A models (19 models,
13 families, variant a, rotation 0), corpora separately, u16 and u8, and computes:

  cell: g = sum(nq - nfp) / sum(n), K = sum(kl) / sum(n), R = sum(nq - nfp) / sum(kl);
  same-text difference: sum(nq - nfp)_lang - sum(nq - nfp)_eng, and the same for kl;
  95% intervals: shared window bootstrap across languages of a model;
  pool: equal weight per family then per model; hierarchical bootstrap over
        families, models within family, and shared windows.

No rules or verdicts are added; signs are printed as they are.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "results/2026-12-25_ds/kl_vs_nll"
SEED = 20261231
B = 5000

# Pool A: 19 models, 13 families, as in paper numbers_short / fig_surcharge.
MODELS = {
    "eurollm-1.7b": "EuroLLM",
    "falcon3-3b": "Falcon3",
    "gemma-2-2b-it": "Gemma-2",
    "gemma-2-9b-it": "Gemma-2",
    "gemma-3-12b-pt": "Gemma-3",
    "gemma-3-4b-it": "Gemma-3",
    "gemma-3-4b-pt": "Gemma-3",
    "granite-3.3-2b": "Granite",
    "llama-3.1-8b": "Llama-3",
    "llama-3.2-1b": "Llama-3",
    "llama-3.2-3b": "Llama-3",
    "mistral-7b": "Mistral",
    "olmo-2-1b": "OLMo-2",
    "phi-4-mini": "Phi",
    "qwen3-1.7b": "Qwen3",
    "qwen3-14b": "Qwen3",
    "salamandra-2b": "Salamandra",
    "smollm3-3b": "SmolLM3",
    "tinyllama-1.1b": "TinyLlama",
}
LANG_ORDER = ["eng", "deu", "ces", "pol", "bul", "ukr", "tur", "ell"]
CORPUS_ORDER = ["ntrex", "wmt24pp", "flores", "flores48"]
SCHEMES = ["u16", "u8"]


def find_windows():
    paths = {}
    for base in ("results/2026-12-22_bits/data", "results/2026-12-22_support/data"):
        for p in sorted((ROOT / base).glob("*/windows.csv")):
            name = p.parent.name
            if ".rot" in name:
                continue
            model = name.replace(".legacy32", "").replace(".fp32", "")
            if model in MODELS:
                if model in paths:
                    raise RuntimeError(f"duplicate windows.csv for {model}")
                paths[model] = p
    missing = sorted(set(MODELS) - set(paths))
    if missing:
        raise RuntimeError(f"missing windows.csv: {missing}")
    return paths


def load_data(paths):
    data = {}
    for model, path in sorted(paths.items()):
        by_corpus = {}
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                if r["variant"] != "a" or r.get("partner"):
                    continue
                if r["scheme"] not in SCHEMES:
                    continue
                corpus, scheme, lang = r["corpus"], r["scheme"], r["lang"]
                if corpus not in CORPUS_ORDER or lang not in LANG_ORDER:
                    continue
                if r.get("nfp", "") == "" or r.get("nq", "") == "":
                    raise RuntimeError(f"empty nll/nq: {model} {corpus} {scheme} {lang}")
                key = (scheme, lang)
                by_corpus.setdefault(corpus, {}).setdefault(key, []).append(
                    (int(r["window"]), float(r["n"]), float(r["nq"]) - float(r["nfp"]), float(r["kl"])))
        data[model] = {}
        for corpus, cells in by_corpus.items():
            langs = sorted({lang for _, lang in cells})
            Ws = {len(v) for v in cells.values()}
            if len(Ws) != 1:
                raise RuntimeError(f"window count differs: {model} {corpus} {Ws}")
            W = Ws.pop()
            for key, rows in cells.items():
                rows.sort()
                if [x[0] for x in rows] != list(range(W)):
                    raise RuntimeError(f"non-contiguous windows: {model} {corpus} {key}")
            data[model][corpus] = {
                key: {
                    "n": np.array([x[1] for x in rows], float),
                    "d": np.array([x[2] for x in rows], float),
                    "kl": np.array([x[3] for x in rows], float),
                }
                for key, rows in cells.items()
            }
    return data


def fmt(x):
    if x is None:
        return ""
    if isinstance(x, float) and not np.isfinite(x):
        return ""
    return f"{float(x):.12g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = find_windows()
    data = load_data(paths)

    corpora = [c for c in CORPUS_ORDER if any(c in d for d in data.values())]
    rng = np.random.default_rng(SEED)
    cell_idx = {}
    for corpus in corpora:
        Ws = {v["n"].shape[0] for d in data.values() for key, v in d.get(corpus, {}).items()}
        if len(Ws) != 1:
            raise RuntimeError(f"window count differs across models for {corpus}: {Ws}")
        W = Ws.pop()
        cell_idx[corpus] = rng.integers(0, W, size=(B, W), dtype=np.int16)

    cells = []
    for corpus in corpora:
        idx = cell_idx[corpus]
        W = idx.shape[1]
        for scheme in SCHEMES:
            for model in sorted(m for m in MODELS if corpus in data[m]):
                cells_m = data[model][corpus]
                if not all((scheme, lang) in cells_m for lang in LANG_ORDER if any(k[1] == lang for k in cells_m)):
                    raise RuntimeError(f"missing scheme {scheme} in {model} {corpus}")
                langs = [l for l in LANG_ORDER if (scheme, l) in cells_m]
                assert "eng" in langs
                eng = cells_m[(scheme, "eng")]
                for lang in langs:
                    x = cells_m[(scheme, lang)]
                    n, d, kl = x["n"], x["d"], x["kl"]
                    N, D, K = float(n.sum()), float(d.sum()), float(kl.sum())
                    g, k_per_token, ratio = D / N, K / N, D / K
                    nb = n[idx].sum(axis=1)
                    db = d[idx].sum(axis=1)
                    kb = kl[idx].sum(axis=1)
                    gb, ktb, rb = db / nb, kb / nb, db / kb
                    g_lo, g_hi = np.percentile(gb, [2.5, 97.5])
                    k_lo, k_hi = np.percentile(ktb, [2.5, 97.5])
                    r_lo, r_hi = np.percentile(rb, [2.5, 97.5])
                    if lang == "eng":
                        dn = dkl = dn_lo = dn_hi = dkl_lo = dkl_hi = None
                    else:
                        dd = d - eng["d"]
                        dkl = kl - eng["kl"]
                        dn = float(dd.sum())
                        dkl_s = float(dkl.sum())
                        dnb = dd[idx].sum(axis=1)
                        dkb = dkl[idx].sum(axis=1)
                        dn_lo, dn_hi = np.percentile(dnb, [2.5, 97.5])
                        dkl_lo, dkl_hi = np.percentile(dkb, [2.5, 97.5])
                    cells.append(dict(
                        corpus=corpus, scheme=scheme, model=model, family=MODELS[model],
                        language=lang, is_english=str(lang == "eng").lower(),
                        windows=W, tokens=fmt(N),
                        g=fmt(g), g_lo=fmt(g_lo), g_hi=fmt(g_hi),
                        K=fmt(k_per_token), K_lo=fmt(k_lo), K_hi=fmt(k_hi),
                        R=fmt(ratio), R_lo=fmt(r_lo), R_hi=fmt(r_hi),
                        delta_nll_text=fmt(dn), delta_nll_text_lo=fmt(dn_lo), delta_nll_text_hi=fmt(dn_hi),
                        delta_kl_text=fmt(dkl_s if lang != "eng" else None),
                        delta_kl_text_lo=fmt(dkl_lo), delta_kl_text_hi=fmt(dkl_hi),
                    ))
    cell_fields = ["corpus", "scheme", "model", "family", "language", "is_english", "windows", "tokens",
                   "g", "g_lo", "g_hi", "K", "K_lo", "K_hi", "R", "R_lo", "R_hi",
                   "delta_nll_text", "delta_nll_text_lo", "delta_nll_text_hi",
                   "delta_kl_text", "delta_kl_text_lo", "delta_kl_text_hi"]
    with open(out_dir / "cells.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cell_fields, lineterminator="\n")
        w.writeheader()
        w.writerows(cells)

    # counts of cells: all non-English cell rows, and separately all languages
    counts = {}
    for label, subset in (("non_english", [r for r in cells if r["is_english"] == "false"]),
                          ("all_languages", cells)):
        per = {}
        for corpus in corpora:
            for scheme in SCHEMES:
                rows = [r for r in subset if r["corpus"] == corpus and r["scheme"] == scheme]
                per[f"{corpus}|{scheme}"] = dict(
                    n_cells=len(rows),
                    g_negative=sum(float(r["g"]) < 0 for r in rows),
                    g_ci_below_zero=sum(float(r["g_hi"]) < 0 for r in rows),
                )
        counts[label] = dict(
            n_cells=len(subset),
            g_negative=sum(float(r["g"]) < 0 for r in subset),
            g_ci_below_zero=sum(float(r["g_hi"]) < 0 for r in subset),
            by_corpus_scheme=per,
        )
    (out_dir / "counts.json").write_text(json.dumps(counts, indent=1) + "\n", encoding="utf-8")

    # By language and pool: hierarchical bootstrap over families, models in family, windows.
    pool_rows = []
    for corpus in corpora:
        models = sorted(m for m in MODELS if corpus in data[m])
        families = sorted({MODELS[m] for m in models})
        fam_models = {fa: [m for m in models if MODELS[m] == fa] for fa in families}
        # non-English languages present for all models
        common = None
        for m in models:
            ls = {lang for (sch, lang) in data[m][corpus] if sch == SCHEMES[0] and lang != "eng"}
            common = ls if common is None else common & ls
        langs = [l for l in LANG_ORDER if l != "eng" and l in common]
        if not langs:
            continue
        M, L = len(models), len(langs)
        F = len(families)
        fam_idx = [[models.index(m) for m in fam_models[fa]] for fa in families]
        weights_point = np.zeros(M)
        for fi, idxs in enumerate(fam_idx):
            weights_point[idxs] = 1.0 / F / len(idxs)
        for scheme in SCHEMES:
            Ws = {data[m][corpus][(scheme, "eng")]["n"].shape[0] for m in models}
            if len(Ws) != 1:
                raise RuntimeError(f"window count differs in pool {corpus} {scheme}: {Ws}")
            W = Ws.pop()
            DN = np.empty((M, L, W), dtype=np.float64)
            DK = np.empty((M, L, W), dtype=np.float64)
            for mi, m in enumerate(models):
                eng = data[m][corpus][(scheme, "eng")]
                for li, lang in enumerate(langs):
                    x = data[m][corpus][(scheme, lang)]
                    DN[mi, li] = x["d"] - eng["d"]
                    DK[mi, li] = x["kl"] - eng["kl"]
            point_lang_nll = weights_point @ DN.sum(axis=2)
            point_lang_kl = weights_point @ DK.sum(axis=2)
            point_pool_nll = float(point_lang_nll.mean())
            point_pool_kl = float(point_lang_kl.mean())
            rngp = np.random.default_rng(SEED + 1000 + corpora.index(corpus) * 10 + SCHEMES.index(scheme))
            boot_nll = np.empty((B, L), dtype=np.float64)
            boot_kl = np.empty((B, L), dtype=np.float64)
            prob_fam = np.full(F, 1.0 / F)
            for b in range(B):
                fam_counts = rngp.multinomial(F, prob_fam)
                wts = np.zeros(M, dtype=np.float64)
                for fi, count in enumerate(fam_counts):
                    if count == 0:
                        continue
                    idxs = fam_idx[fi]
                    nf = len(idxs)
                    cm = rngp.multinomial(int(count) * nf, np.full(nf, 1.0 / nf))
                    wts[idxs] += cm / (F * nf)
                wb = rngp.integers(0, W, size=W)
                sn = DN[:, :, wb].sum(axis=2)
                sk = DK[:, :, wb].sum(axis=2)
                boot_nll[b] = wts @ sn
                boot_kl[b] = wts @ sk
            for li, lang in enumerate(langs):
                nlo, nhi = np.percentile(boot_nll[:, li], [2.5, 97.5])
                klo, khi = np.percentile(boot_kl[:, li], [2.5, 97.5])
                pool_rows.append(dict(
                    corpus=corpus, scheme=scheme, scope="language", language=lang,
                    n_models=M, n_families=F,
                    delta_nll_text=fmt(point_lang_nll[li]), delta_nll_text_lo=fmt(nlo),
                    delta_nll_text_hi=fmt(nhi),
                    delta_kl_text=fmt(point_lang_kl[li]), delta_kl_text_lo=fmt(klo),
                    delta_kl_text_hi=fmt(khi),
                ))
            bn_pool = boot_nll.mean(axis=1)
            bk_pool = boot_kl.mean(axis=1)
            nlo, nhi = np.percentile(bn_pool, [2.5, 97.5])
            klo, khi = np.percentile(bk_pool, [2.5, 97.5])
            pool_rows.append(dict(
                corpus=corpus, scheme=scheme, scope="pool", language="pool_non_english",
                n_models=M, n_families=F,
                delta_nll_text=fmt(point_pool_nll), delta_nll_text_lo=fmt(nlo),
                delta_nll_text_hi=fmt(nhi),
                delta_kl_text=fmt(point_pool_kl), delta_kl_text_lo=fmt(klo),
                delta_kl_text_hi=fmt(khi),
            ))
    pool_fields = ["corpus", "scheme", "scope", "language", "n_models", "n_families",
                   "delta_nll_text", "delta_nll_text_lo", "delta_nll_text_hi",
                   "delta_kl_text", "delta_kl_text_lo", "delta_kl_text_hi"]
    with open(out_dir / "languages_pool.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pool_fields, lineterminator="\n")
        w.writeheader()
        w.writerows(pool_rows)

    # Family median (equal family weight) and bootstrap interval, same hierarchical design.
    family_rows = []
    for corpus in corpora:
        models = sorted(m for m in MODELS if corpus in data[m])
        families = sorted({MODELS[m] for m in models})
        fam_idx = [[models.index(m) for m in models if MODELS[m] == fa] for fa in families]
        common = None
        for m in models:
            ls = {lang for (sch, lang) in data[m][corpus] if sch == SCHEMES[0] and lang != "eng"}
            common = ls if common is None else common & ls
        langs = [l for l in LANG_ORDER if l != "eng" and l in common]
        M, L, F = len(models), len(langs), len(families)
        for scheme in SCHEMES:
            W = data[models[0]][corpus][(scheme, "eng")]["n"].shape[0]
            DN = np.empty((M, L, W), dtype=np.float64)
            DK = np.empty((M, L, W), dtype=np.float64)
            for mi, m in enumerate(models):
                eng = data[m][corpus][(scheme, "eng")]
                for li, lang in enumerate(langs):
                    x = data[m][corpus][(scheme, lang)]
                    DN[mi, li] = x["d"] - eng["d"]
                    DK[mi, li] = x["kl"] - eng["kl"]
            model_nll = DN.sum(axis=2).mean(axis=1)
            model_kl = DK.sum(axis=2).mean(axis=1)
            fam_point_nll = np.array([model_nll[idxs].mean() for idxs in fam_idx])
            fam_point_kl = np.array([model_kl[idxs].mean() for idxs in fam_idx])
            point_nll = float(np.median(fam_point_nll))
            point_kl = float(np.median(fam_point_kl))
            largest_i = int(np.argmax(fam_point_nll))
            rngf = np.random.default_rng(SEED + 7000 + corpora.index(corpus) * 10 + SCHEMES.index(scheme))
            boot_nll = np.empty(B, dtype=np.float64)
            boot_kl = np.empty(B, dtype=np.float64)
            for b in range(B):
                fam_draw = rngf.integers(0, F, size=F)
                wb = rngf.integers(0, W, size=W)
                mn = DN[:, :, wb].sum(axis=2).mean(axis=1)
                mk = DK[:, :, wb].sum(axis=2).mean(axis=1)
                vn = np.empty(F, dtype=np.float64)
                vk = np.empty(F, dtype=np.float64)
                for j, fi in enumerate(fam_draw):
                    idxs = fam_idx[fi]
                    nf = len(idxs)
                    if nf == 1:
                        vn[j] = mn[idxs[0]]
                        vk[j] = mk[idxs[0]]
                    else:
                        pick = rngf.integers(0, nf, size=nf)
                        sel = np.asarray(idxs)[pick]
                        vn[j] = mn[sel].mean()
                        vk[j] = mk[sel].mean()
                boot_nll[b] = np.median(vn)
                boot_kl[b] = np.median(vk)
            nlo, nhi = np.percentile(boot_nll, [2.5, 97.5])
            klo, khi = np.percentile(boot_kl, [2.5, 97.5])
            family_rows.append(dict(
                corpus=corpus, scheme=scheme, n_models=M, n_families=F,
                dnll_family_median=fmt(point_nll), dnll_family_median_lo=fmt(nlo),
                dnll_family_median_hi=fmt(nhi),
                dkl_family_median=fmt(point_kl), dkl_family_median_lo=fmt(klo),
                dkl_family_median_hi=fmt(khi),
                largest_family=families[largest_i],
                dnll_largest_family=fmt(float(fam_point_nll[largest_i])),
                dkl_largest_family=fmt(float(fam_point_kl[largest_i])),
            ))
    family_fields = ["corpus", "scheme", "n_models", "n_families",
                     "dnll_family_median", "dnll_family_median_lo", "dnll_family_median_hi",
                     "dkl_family_median", "dkl_family_median_lo", "dkl_family_median_hi",
                     "largest_family", "dnll_largest_family", "dkl_largest_family"]
    with open(out_dir / "family_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=family_fields, lineterminator="\n")
        w.writeheader()
        w.writerows(family_rows)

    print("models", len(MODELS), "files", len(paths), "cells", len(cells), "pool_rows", len(pool_rows))
    for r in family_rows:
        print("family", r["corpus"], r["scheme"], "median",
              r["dnll_family_median"], f"[{r['dnll_family_median_lo']}, {r['dnll_family_median_hi']}]",
              "kl", r["dkl_family_median"], "largest", r["largest_family"], r["dnll_largest_family"])
    print("counts non_english", {k: v for k, v in counts["non_english"].items() if k != "by_corpus_scheme"})
    for r in pool_rows:
        if r["scope"] == "pool":
            print(r["corpus"], r["scheme"], "pool delta_nll",
                  r["delta_nll_text"], f"[{r['delta_nll_text_lo']}, {r['delta_nll_text_hi']}]",
                  "delta_kl", r["delta_kl_text"], f"[{r['delta_kl_text_lo']}, {r['delta_kl_text_hi']}]")


if __name__ == "__main__":
    sys.exit(main())
