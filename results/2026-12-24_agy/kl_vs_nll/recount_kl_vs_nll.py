#!/usr/bin/env python3
"""Blind independent CPU-only recount of KL change vs NLL increase (Pool A).

Reads windows.csv directly from git commit 6035bef882cb65415ef340d524d39c7f9be34627
(definition in results/2026-12-22_support/PLAN.md, entry 31.12 11:40).
Uses only the Python standard library and numpy.

Usage:
    python3 recount_kl_vs_nll.py --selftest
    python3 recount_kl_vs_nll.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import pathlib
import subprocess
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
DATA_COMMIT = "6035bef882cb65415ef340d524d39c7f9be34627"
OUT_DIR = pathlib.Path(__file__).resolve().parent

B_DRAWS = 10000
SEED = 20261231
SCHEMES = ("u16", "u8")

# Exact Pool A: 19 models, 13 families (matching paper/data/fig_surcharge.csv, excluding Qwen3-8B).
POOL_A: List[Tuple[str, str, str]] = [
    ("EuroLLM", "eurollm-1.7b", "results/2026-12-22_bits/data/eurollm-1.7b.legacy32/windows.csv"),
    ("Falcon3", "falcon3-3b", "results/2026-12-22_support/data/falcon3-3b.legacy32/windows.csv"),
    ("Gemma-2", "gemma-2-2b-it", "results/2026-12-22_support/data/gemma-2-2b-it.legacy32/windows.csv"),
    ("Gemma-2", "gemma-2-9b-it", "results/2026-12-22_bits/data/gemma-2-9b-it.legacy32/windows.csv"),
    ("Gemma-3", "gemma-3-4b-pt", "results/2026-12-22_bits/data/gemma-3-4b-pt.legacy32/windows.csv"),
    ("Gemma-3", "gemma-3-4b-it", "results/2026-12-22_support/data/gemma-3-4b-it.legacy32/windows.csv"),
    ("Gemma-3", "gemma-3-12b-pt", "results/2026-12-22_bits/data/gemma-3-12b-pt.legacy32/windows.csv"),
    ("Granite", "granite-3.3-2b", "results/2026-12-22_support/data/granite-3.3-2b.legacy32/windows.csv"),
    ("Llama-3", "llama-3.2-1b", "results/2026-12-22_support/data/llama-3.2-1b.legacy32/windows.csv"),
    ("Llama-3", "llama-3.2-3b", "results/2026-12-22_bits/data/llama-3.2-3b.legacy32/windows.csv"),
    ("Llama-3", "llama-3.1-8b", "results/2026-12-22_bits/data/llama-3.1-8b.legacy32/windows.csv"),
    ("Mistral", "mistral-7b", "results/2026-12-22_support/data/mistral-7b.legacy32/windows.csv"),
    ("OLMo-2", "olmo-2-1b", "results/2026-12-22_bits/data/olmo-2-1b.fp32/windows.csv"),
    ("Phi", "phi-4-mini", "results/2026-12-22_support/data/phi-4-mini.legacy32/windows.csv"),
    ("Qwen3", "qwen3-1.7b", "results/2026-12-22_bits/data/qwen3-1.7b.legacy32/windows.csv"),
    ("Qwen3", "qwen3-14b", "results/2026-12-22_bits/data/qwen3-14b.legacy32/windows.csv"),
    ("Salamandra", "salamandra-2b", "results/2026-12-22_support/data/salamandra-2b.legacy32/windows.csv"),
    ("SmolLM3", "smollm3-3b", "results/2026-12-22_bits/data/smollm3-3b.legacy32/windows.csv"),
    ("TinyLlama", "tinyllama-1.1b", "results/2026-12-22_support/data/tinyllama-1.1b.fp32/windows.csv"),
]

ALL_LANGS_8 = ("eng", "deu", "ces", "pol", "bul", "ukr", "tur", "ell")
NON_ENG_7 = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell")
CORPORA_SPEC: List[Tuple[str, Tuple[str, ...], Tuple[str, ...], str, str]] = [
    ("ntrex", ALL_LANGS_8, NON_ENG_7, "all8", "noneng7"),
    ("flores", ALL_LANGS_8, NON_ENG_7, "all8", "noneng7"),
    ("wmt24pp", ALL_LANGS_8, NON_ENG_7, "all8", "noneng7"),
    ("flores48", ("eng", "ukr"), ("ukr",), "all2", "noneng1"),
]


def ci95(arr: np.ndarray) -> Dict[str, float]:
    """Row 0 is the point estimate; rows 1..B are bootstrap replicates."""
    point = float(arr[0])
    reps = arr[1:]
    finite = reps[np.isfinite(reps)]
    if len(finite) == 0:
        return {"point": point, "lo": float("nan"), "hi": float("nan")}
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return {"point": point, "lo": float(lo), "hi": float(hi)}


def ci95_reps(point: float, reps: np.ndarray) -> Dict[str, float]:
    finite = reps[np.isfinite(reps)]
    if len(finite) == 0:
        return {"point": float(point), "lo": float("nan"), "hi": float("nan")}
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return {"point": float(point), "lo": float(lo), "hi": float(hi)}


def distribution_stats(vals: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    if len(a) == 0:
        return {"n_cells": 0}
    q25, med, q75 = np.percentile(a, [25.0, 50.0, 75.0])
    return {
        "n_cells": int(len(a)),
        "min": float(a.min()),
        "q25": float(q25),
        "median": float(med),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "max": float(a.max()),
        "mean": float(a.mean()),
    }


def make_window_counts(rng: np.random.Generator, n_windows: int, b_draws: int) -> np.ndarray:
    """Return [b_draws + 1, n_windows] integer count matrix; row 0 is all ones."""
    idx = rng.integers(0, n_windows, size=(b_draws, n_windows))
    counts = np.zeros((b_draws + 1, n_windows), dtype=np.float64)
    counts[0] = 1.0
    np.add.at(counts, (np.repeat(np.arange(1, b_draws + 1), n_windows), idx.ravel()), 1.0)
    return counts


class HierSampler:
    """Shared 3-level bootstrap sampler: families -> models within family -> windows."""

    def __init__(
        self,
        fam_to_models: Dict[str, List[str]],
        b_draws: int,
        rng: np.random.Generator,
    ) -> None:
        self.fams = sorted(fam_to_models.keys())
        self.fam_to_models = {f: list(fam_to_models[f]) for f in self.fams}
        self.n_fams = len(self.fams)
        self.n_models = sum(len(v) for v in self.fam_to_models.values())
        self.b_draws = b_draws
        self.fam_idx = rng.integers(0, self.n_fams, size=(b_draws, self.n_fams))
        self.mod_idx: List[np.ndarray | None] = []
        for f in self.fams:
            k = len(self.fam_to_models[f])
            if k > 1:
                self.mod_idx.append(rng.integers(0, k, size=(b_draws, self.n_fams, k)))
            else:
                self.mod_idx.append(None)

    def aggregate(self, model_arrays: Dict[str, np.ndarray]) -> Dict[str, object]:
        """Aggregate {model: [B+1]} with equal weight per family, then model."""
        fam_mats = [
            np.stack([model_arrays[m] for m in self.fam_to_models[f]], axis=0)
            for f in self.fams
        ]
        # Point estimates per family (row 0).
        fam_pts = np.array([mat[:, 0].mean() for mat in fam_mats], dtype=np.float64)
        mean_pt = float(fam_pts.mean())
        med_pt = float(np.median(fam_pts))

        # 3-level bootstrap (families -> models within drawn family -> shared windows).
        slots_3l = np.empty((self.b_draws, self.n_fams), dtype=np.float64)
        for f_i, mat in enumerate(fam_mats):
            mask = self.fam_idx == f_i
            if not mask.any():
                continue
            bs, js = np.nonzero(mask)
            if mat.shape[0] == 1:
                slots_3l[bs, js] = mat[0, bs + 1]
            else:
                picked = self.mod_idx[f_i][bs, js]  # (hits, k_f)
                slots_3l[bs, js] = mat[picked, (bs + 1)[:, None]].mean(axis=1)
        mean_3l = slots_3l.mean(axis=1)
        med_3l = np.median(slots_3l, axis=1)

        # 2-level bootstrap (families + shared windows, fixed within-family mean).
        fam_2l_all = np.stack([mat.mean(axis=0) for mat in fam_mats], axis=1)  # (B+1, F)
        slots_2l = fam_2l_all[np.arange(1, self.b_draws + 1)[:, None], self.fam_idx]
        mean_2l = slots_2l.mean(axis=1)
        med_2l = np.median(slots_2l, axis=1)

        return {
            "n_families": int(self.n_fams),
            "n_models": int(self.n_models),
            "family_mean": ci95_reps(mean_pt, mean_3l),
            "family_median": ci95_reps(med_pt, med_3l),
            "ci_2level": {
                "family_mean": ci95_reps(mean_pt, mean_2l),
                "family_median": ci95_reps(med_pt, med_2l),
            },
            "by_family": {f: float(v) for f, v in zip(self.fams, fam_pts)},
        }


def load_windows_from_git(repo_root: pathlib.Path, commit: str, rel_path: str) -> Tuple[str, Dict[Tuple[str, str, str], Dict[int, Dict[str, float]]]]:
    raw_bytes = subprocess.check_output(
        ["git", "-C", str(repo_root), "show", f"{commit}:{rel_path}"]
    )
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    data: Dict[Tuple[str, str, str], Dict[int, Dict[str, float]]] = {}
    reader = csv.DictReader(io.StringIO(raw_bytes.decode("utf-8")))
    for r in reader:
        if r["variant"] != "a" or r["partner"] != "" or r["scheme"] not in SCHEMES:
            continue
        key = (r["corpus"], r["scheme"], r["lang"])
        w = int(r["window"])
        entry = {
            "n": float(r["n"]),
            "kl": float(r["kl"]),
            "nfp": float(r["nfp"]),
            "nq": float(r["nq"]),
        }
        for col, v in entry.items():
            if not math.isfinite(v):
                raise ValueError(f"Non-finite value {col}={v} in {rel_path} {key} w={w}")
        if entry["n"] <= 0.0 or entry["kl"] <= 0.0:
            raise ValueError(f"Non-positive n/kl in {rel_path} {key} w={w}: {entry}")
        bucket = data.setdefault(key, {})
        if w in bucket:
            raise ValueError(f"Duplicate row in {rel_path} {key} w={w}")
        bucket[w] = entry
    return sha256, data


def analyze_dataset(
    raw_by_model: Dict[str, Dict[Tuple[str, str, str], Dict[int, Dict[str, float]]]],
    model_family: Dict[str, str],
    b_draws: int = B_DRAWS,
    seed: int = SEED,
    corpora_spec: Sequence[Tuple[str, Tuple[str, ...], Tuple[str, ...], str, str]] = CORPORA_SPEC,
) -> Tuple[Dict[str, object], List[Dict[str, object]], List[Dict[str, object]]]:
    rng = np.random.default_rng(seed)
    results_corpora: Dict[str, object] = {}
    cell_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []

    for corpus, all_langs, non_eng_langs, all_label, noneng_label in corpora_spec:
        # Select models having all languages and both schemes on this corpus.
        models_here: List[str] = []
        win_ids_by_model: Dict[str, List[int]] = {}
        for m in sorted(raw_by_model.keys()):
            d = raw_by_model[m]
            keys = [(corpus, s, l) for s in SCHEMES for l in all_langs]
            if not all(k in d for k in keys):
                continue
            common = set.intersection(*(set(d[k].keys()) for k in keys))
            if not common:
                continue
            win_ids_by_model[m] = sorted(common)
            models_here.append(m)

        if not models_here:
            continue

        # Verify all models share the exact same window index set for this corpus.
        ref_wins = win_ids_by_model[models_here[0]]
        for m in models_here[1:]:
            if win_ids_by_model[m] != ref_wins:
                raise ValueError(f"Window mismatch on {corpus}: {models_here[0]} vs {m}")
        nw = len(ref_wins)
        expected_wins = list(range(nw))
        if ref_wins != expected_wins:
            raise ValueError(f"Non-contiguous window ids on {corpus}: {ref_wins[:5]}..{ref_wins[-5:]}")

        counts = make_window_counts(rng, nw, b_draws)
        fam_to_models: Dict[str, List[str]] = {}
        for m in models_here:
            fam_to_models.setdefault(model_family[m], []).append(m)
        for f in fam_to_models:
            fam_to_models[f].sort()
        sampler = HierSampler(fam_to_models, b_draws, rng)

        corpus_out: Dict[str, object] = {
            "n_models": len(models_here),
            "n_families": sampler.n_fams,
            "n_windows": nw,
            "models": models_here,
            "families": {f: fam_to_models[f] for f in sampler.fams},
            "all_langs": list(all_langs),
            "non_eng_langs": list(non_eng_langs),
            "schemes": {},
        }

        for sch in SCHEMES:
            # Compute cell bootstrap arrays [B+1].
            g_arr: Dict[Tuple[str, str], np.ndarray] = {}
            k_arr: Dict[Tuple[str, str], np.ndarray] = {}
            r_arr: Dict[Tuple[str, str], np.ndarray] = {}
            dnll_arr: Dict[Tuple[str, str], np.ndarray] = {}
            dkl_arr: Dict[Tuple[str, str], np.ndarray] = {}

            scheme_cells: List[Dict[str, object]] = []
            for m in models_here:
                d = raw_by_model[m]
                # Pre-extract English vectors.
                en_rows = [d[(corpus, sch, "eng")][w] for w in ref_wins]
                en_dn = np.array([x["nq"] - x["nfp"] for x in en_rows], dtype=np.float64)
                en_kl = np.array([x["kl"] for x in en_rows], dtype=np.float64)

                for lang in all_langs:
                    l_rows = [d[(corpus, sch, lang)][w] for w in ref_wins]
                    n_vec = np.array([x["n"] for x in l_rows], dtype=np.float64)
                    kl_vec = np.array([x["kl"] for x in l_rows], dtype=np.float64)
                    dn_vec = np.array([x["nq"] - x["nfp"] for x in l_rows], dtype=np.float64)

                    cn = counts @ n_vec
                    ckl = counts @ kl_vec
                    cdn = counts @ dn_vec
                    g_v = cdn / cn
                    k_v = ckl / cn
                    r_v = cdn / ckl

                    g_arr[(m, lang)] = g_v
                    k_arr[(m, lang)] = k_v
                    r_arr[(m, lang)] = r_v

                    g_ci = ci95(g_v)
                    k_ci = ci95(k_v)
                    r_ci = ci95(r_v)

                    rec: Dict[str, object] = {
                        "corpus": corpus,
                        "scheme": sch,
                        "family": model_family[m],
                        "model": m,
                        "lang": lang,
                        "n_windows": nw,
                        "n_tokens_sum": float(n_vec.sum()),
                        "kl_sum": float(kl_vec.sum()),
                        "dnll_sum": float(dn_vec.sum()),
                        "g": g_ci["point"],
                        "g_lo": g_ci["lo"],
                        "g_hi": g_ci["hi"],
                        "g_neg": bool(g_ci["point"] < 0.0),
                        "g_ci_neg": bool(g_ci["hi"] < 0.0),
                        "K": k_ci["point"],
                        "K_lo": k_ci["lo"],
                        "K_hi": k_ci["hi"],
                        "R": r_ci["point"],
                        "R_lo": r_ci["lo"],
                        "R_hi": r_ci["hi"],
                        "d_nll_text": "",
                        "d_nll_text_lo": "",
                        "d_nll_text_hi": "",
                        "d_nll_sum_all_windows": "",
                        "d_nll_neg": "",
                        "d_nll_ci_neg": "",
                        "d_kl_text": "",
                        "d_kl_text_lo": "",
                        "d_kl_text_hi": "",
                        "d_kl_sum_all_windows": "",
                    }

                    if lang != "eng":
                        dn_diff = dn_vec - en_dn
                        kl_diff = kl_vec - en_kl
                        dnll_v = (counts @ dn_diff) / float(nw)
                        dkl_v = (counts @ kl_diff) / float(nw)
                        dnll_arr[(m, lang)] = dnll_v
                        dkl_arr[(m, lang)] = dkl_v
                        dn_ci = ci95(dnll_v)
                        dk_ci = ci95(dkl_v)
                        rec.update({
                            "d_nll_text": dn_ci["point"],
                            "d_nll_text_lo": dn_ci["lo"],
                            "d_nll_text_hi": dn_ci["hi"],
                            "d_nll_sum_all_windows": float(dn_ci["point"] * nw),
                            "d_nll_neg": bool(dn_ci["point"] < 0.0),
                            "d_nll_ci_neg": bool(dn_ci["hi"] < 0.0),
                            "d_kl_text": dk_ci["point"],
                            "d_kl_text_lo": dk_ci["lo"],
                            "d_kl_text_hi": dk_ci["hi"],
                            "d_kl_sum_all_windows": float(dk_ci["point"] * nw),
                        })

                    cell_rows.append(rec)
                    scheme_cells.append(rec)

            def add_summary(group: str, metric: str, agg: Dict[str, object], r_dist: Dict[str, float] | None = None,
                            neg_count: int | None = None, neg_ci_count: int | None = None, n_cells: int | None = None) -> None:
                fm = agg["family_mean"]
                fmed = agg["family_median"]
                fm2 = agg["ci_2level"]["family_mean"]
                fmed2 = agg["ci_2level"]["family_median"]
                summary_rows.append({
                    "corpus": corpus,
                    "scheme": sch,
                    "group": group,
                    "metric": metric,
                    "n_families": agg["n_families"],
                    "n_models": agg["n_models"],
                    "n_cells": "" if n_cells is None else n_cells,
                    "family_mean": fm["point"],
                    "family_mean_lo": fm["lo"],
                    "family_mean_hi": fm["hi"],
                    "family_median": fmed["point"],
                    "family_median_lo": fmed["lo"],
                    "family_median_hi": fmed["hi"],
                    "family_mean_2l_lo": fm2["lo"],
                    "family_mean_2l_hi": fm2["hi"],
                    "family_median_2l_lo": fmed2["lo"],
                    "family_median_2l_hi": fmed2["hi"],
                    "cell_q25": "" if not r_dist else r_dist["q25"],
                    "cell_median": "" if not r_dist else r_dist["median"],
                    "cell_q75": "" if not r_dist else r_dist["q75"],
                    "neg_cells": "" if neg_count is None else neg_count,
                    "neg_ci_cells": "" if neg_ci_count is None else neg_ci_count,
                })

            by_lang_out: Dict[str, object] = {}
            neg_counts_by_lang: Dict[str, Dict[str, int]] = {}
            d_nll_neg_by_lang: Dict[str, Dict[str, int]] = {}

            for lang in all_langs:
                g_agg = sampler.aggregate({m: g_arr[(m, lang)] for m in models_here})
                k_agg = sampler.aggregate({m: k_arr[(m, lang)] for m in models_here})
                r_agg = sampler.aggregate({m: r_arr[(m, lang)] for m in models_here})
                r_vals = [float(r_arr[(m, lang)][0]) for m in models_here]
                r_dist = distribution_stats(r_vals)
                lang_cells = [c for c in scheme_cells if c["lang"] == lang]
                g_neg_n = sum(1 for c in lang_cells if c["g_neg"])
                g_ci_neg_n = sum(1 for c in lang_cells if c["g_ci_neg"])
                neg_counts_by_lang[lang] = {"n_cells": len(lang_cells), "g_neg": g_neg_n, "g_ci_neg": g_ci_neg_n}

                entry_l: Dict[str, object] = {
                    "g": g_agg,
                    "K": k_agg,
                    "R": r_agg,
                    "R_cells": r_dist,
                    "ratio_of_pooled_means": float(g_agg["family_mean"]["point"] / k_agg["family_mean"]["point"]),
                    "ratio_of_pooled_medians": float(g_agg["family_median"]["point"] / k_agg["family_median"]["point"]),
                    "g_neg_cells": g_neg_n,
                    "g_ci_neg_cells": g_ci_neg_n,
                }
                add_summary(lang, "g", g_agg, neg_count=g_neg_n, neg_ci_count=g_ci_neg_n, n_cells=len(lang_cells))
                add_summary(lang, "K", k_agg, n_cells=len(lang_cells))
                add_summary(lang, "R", r_agg, r_dist=r_dist, n_cells=len(lang_cells))

                if lang != "eng":
                    dn_agg = sampler.aggregate({m: dnll_arr[(m, lang)] for m in models_here})
                    dk_agg = sampler.aggregate({m: dkl_arr[(m, lang)] for m in models_here})
                    dn_neg_n = sum(1 for c in lang_cells if c["d_nll_neg"])
                    dn_ci_neg_n = sum(1 for c in lang_cells if c["d_nll_ci_neg"])
                    d_nll_neg_by_lang[lang] = {"n_cells": len(lang_cells), "d_nll_neg": dn_neg_n, "d_nll_ci_neg": dn_ci_neg_n}
                    entry_l["d_nll_text"] = dn_agg
                    entry_l["d_kl_text"] = dk_agg
                    entry_l["d_nll_text_sum_all_windows_mean"] = float(dn_agg["family_mean"]["point"] * nw)
                    entry_l["d_kl_text_sum_all_windows_mean"] = float(dk_agg["family_mean"]["point"] * nw)
                    entry_l["d_nll_neg_cells"] = dn_neg_n
                    entry_l["d_nll_ci_neg_cells"] = dn_ci_neg_n
                    add_summary(lang, "d_nll_text", dn_agg, neg_count=dn_neg_n, neg_ci_count=dn_ci_neg_n, n_cells=len(lang_cells))
                    add_summary(lang, "d_kl_text", dk_agg, n_cells=len(lang_cells))

                by_lang_out[lang] = entry_l

            # Pool across all languages and across non-English languages.
            pools_out: Dict[str, object] = {}
            for pool_name, langs_set, include_diff in (
                (all_label, all_langs, False),
                (noneng_label, non_eng_langs, True),
            ):
                g_m = {m: np.mean([g_arr[(m, l)] for l in langs_set], axis=0) for m in models_here}
                k_m = {m: np.mean([k_arr[(m, l)] for l in langs_set], axis=0) for m in models_here}
                r_m = {m: np.mean([r_arr[(m, l)] for l in langs_set], axis=0) for m in models_here}
                g_agg = sampler.aggregate(g_m)
                k_agg = sampler.aggregate(k_m)
                r_agg = sampler.aggregate(r_m)
                p_cells = [c for c in scheme_cells if c["lang"] in langs_set]
                r_dist = distribution_stats([float(c["R"]) for c in p_cells])
                g_neg_n = sum(1 for c in p_cells if c["g_neg"])
                g_ci_neg_n = sum(1 for c in p_cells if c["g_ci_neg"])

                p_entry: Dict[str, object] = {
                    "langs": list(langs_set),
                    "n_cells": len(p_cells),
                    "g": g_agg,
                    "K": k_agg,
                    "R": r_agg,
                    "R_cells": r_dist,
                    "ratio_of_pooled_means": float(g_agg["family_mean"]["point"] / k_agg["family_mean"]["point"]),
                    "ratio_of_pooled_medians": float(g_agg["family_median"]["point"] / k_agg["family_median"]["point"]),
                    "g_neg_cells": g_neg_n,
                    "g_ci_neg_cells": g_ci_neg_n,
                }
                add_summary(pool_name, "g", g_agg, neg_count=g_neg_n, neg_ci_count=g_ci_neg_n, n_cells=len(p_cells))
                add_summary(pool_name, "K", k_agg, n_cells=len(p_cells))
                add_summary(pool_name, "R", r_agg, r_dist=r_dist, n_cells=len(p_cells))

                if include_diff:
                    dn_m = {m: np.mean([dnll_arr[(m, l)] for l in langs_set], axis=0) for m in models_here}
                    dk_m = {m: np.mean([dkl_arr[(m, l)] for l in langs_set], axis=0) for m in models_here}
                    dn_agg = sampler.aggregate(dn_m)
                    dk_agg = sampler.aggregate(dk_m)
                    dn_neg_n = sum(1 for c in p_cells if c["d_nll_neg"])
                    dn_ci_neg_n = sum(1 for c in p_cells if c["d_nll_ci_neg"])
                    p_entry["d_nll_text"] = dn_agg
                    p_entry["d_kl_text"] = dk_agg
                    p_entry["d_nll_text_sum_all_windows_mean"] = float(dn_agg["family_mean"]["point"] * nw)
                    p_entry["d_kl_text_sum_all_windows_mean"] = float(dk_agg["family_mean"]["point"] * nw)
                    p_entry["d_nll_neg_cells"] = dn_neg_n
                    p_entry["d_nll_ci_neg_cells"] = dn_ci_neg_n
                    add_summary(pool_name, "d_nll_text", dn_agg, neg_count=dn_neg_n, neg_ci_count=dn_ci_neg_n, n_cells=len(p_cells))
                    add_summary(pool_name, "d_kl_text", dk_agg, n_cells=len(p_cells))

                pools_out[pool_name] = p_entry

            g_neg_list = [
                {
                    "family": c["family"], "model": c["model"], "lang": c["lang"],
                    "g": c["g"], "g_lo": c["g_lo"], "g_hi": c["g_hi"],
                    "g_ci_neg": c["g_ci_neg"], "K": c["K"], "R": c["R"],
                }
                for c in scheme_cells if c["g_neg"]
            ]
            d_nll_neg_list = [
                {
                    "family": c["family"], "model": c["model"], "lang": c["lang"],
                    "d_nll_text": c["d_nll_text"], "d_nll_text_lo": c["d_nll_text_lo"],
                    "d_nll_text_hi": c["d_nll_text_hi"], "d_nll_ci_neg": c["d_nll_ci_neg"],
                    "d_kl_text": c["d_kl_text"],
                }
                for c in scheme_cells if c["lang"] != "eng" and c["d_nll_neg"]
            ]

            corpus_out["schemes"][sch] = {
                "by_lang": by_lang_out,
                "pools": pools_out,
                "neg_counts_by_lang": neg_counts_by_lang,
                "d_nll_neg_by_lang": d_nll_neg_by_lang,
                "g_neg_cells_list": g_neg_list,
                "d_nll_neg_cells_list": d_nll_neg_list,
            }

        results_corpora[corpus] = corpus_out

    return results_corpora, cell_rows, summary_rows


def run_selftest() -> None:
    # Synthetic 2-family dataset: FamA has 1 model (mA), FamB has 3 models (mB1, mB2, mB3).
    # Two windows (0, 1), two languages (eng, ukr), schemes (u16, u8).
    def mk_rows(n_vals, kl_vals, nfp_vals, nq_vals):
        return {
            i: {"n": float(n_vals[i]), "kl": float(kl_vals[i]), "nfp": float(nfp_vals[i]), "nq": float(nq_vals[i])}
            for i in range(len(n_vals))
        }

    # mA (FamA): ukr has negative NLL gain on BOTH windows => g < 0 and g_ci_hi < 0!
    raw = {
        "mA": {
            ("syn", "u16", "eng"): mk_rows([10, 10], [2, 2], [100, 100], [101, 101]),   # dn=[1,1], g=0.1, K=0.2, R=0.5
            ("syn", "u16", "ukr"): mk_rows([20, 20], [4, 4], [200, 200], [198, 198]),   # dn=[-2,-2], g=-0.1, K=0.2, R=-0.5, d_nll_text=-3, d_kl_text=2
            ("syn", "u8", "eng"): mk_rows([10, 10], [2, 2], [100, 100], [102, 102]),
            ("syn", "u8", "ukr"): mk_rows([20, 20], [4, 4], [200, 200], [204, 204]),
        },
        "mB1": {
            ("syn", "u16", "eng"): mk_rows([10, 10], [2, 2], [100, 100], [102, 102]),   # g=0.2, R=1.0
            ("syn", "u16", "ukr"): mk_rows([10, 10], [4, 4], [100, 100], [102, 102]),   # g=0.2, R=0.5, d_nll_text=0, d_kl_text=2
            ("syn", "u8", "eng"): mk_rows([10, 10], [2, 2], [100, 100], [102, 102]),
            ("syn", "u8", "ukr"): mk_rows([10, 10], [4, 4], [100, 100], [102, 102]),
        },
        "mB2": {
            ("syn", "u16", "eng"): mk_rows([10, 10], [2, 2], [100, 100], [104, 104]),   # g=0.4, R=2.0
            ("syn", "u16", "ukr"): mk_rows([10, 10], [4, 4], [100, 100], [106, 106]),   # g=0.6, R=1.5, d_nll_text=2, d_kl_text=2
            ("syn", "u8", "eng"): mk_rows([10, 10], [2, 2], [100, 100], [102, 102]),
            ("syn", "u8", "ukr"): mk_rows([10, 10], [4, 4], [100, 100], [102, 102]),
        },
        "mB3": {
            ("syn", "u16", "eng"): mk_rows([10, 10], [2, 2], [100, 100], [106, 106]),   # g=0.6, R=3.0
            ("syn", "u16", "ukr"): mk_rows([10, 10], [4, 4], [100, 100], [110, 110]),   # g=1.0, R=2.5, d_nll_text=4, d_kl_text=2
            ("syn", "u8", "eng"): mk_rows([10, 10], [2, 2], [100, 100], [102, 102]),
            ("syn", "u8", "ukr"): mk_rows([10, 10], [4, 4], [100, 100], [102, 102]),
        },
    }
    fam = {"mA": "FamA", "mB1": "FamB", "mB2": "FamB", "mB3": "FamB"}
    spec = [("syn", ("eng", "ukr"), ("ukr",), "all2", "noneng1")]
    res, cells, _ = analyze_dataset(raw, fam, b_draws=500, seed=42, corpora_spec=spec)
    u16 = res["syn"]["schemes"]["u16"]

    # Equal family weight: FamA ukr g=-0.1, FamB ukr g=(0.2+0.6+1.0)/3 = 0.6 => mean = 0.25, median = 0.25.
    ukr = u16["by_lang"]["ukr"]
    assert math.isclose(ukr["g"]["family_mean"]["point"], 0.25, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(ukr["g"]["family_median"]["point"], 0.25, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(ukr["g"]["by_family"]["FamA"], -0.1, abs_tol=1e-12)
    assert math.isclose(ukr["g"]["by_family"]["FamB"], 0.6, abs_tol=1e-12)
    assert math.isclose(ukr["K"]["family_mean"]["point"], 0.3, abs_tol=1e-12)  # (0.2 + 0.4)/2
    assert math.isclose(ukr["R"]["family_mean"]["point"], 0.5, abs_tol=1e-12)  # (-0.5 + 1.5)/2
    # d_nll_text: FamA=-3, FamB=(0+2+4)/3=2 => mean=-0.5; d_kl_text: both 2.0
    assert math.isclose(ukr["d_nll_text"]["family_mean"]["point"], -0.5, abs_tol=1e-12)
    assert math.isclose(ukr["d_kl_text"]["family_mean"]["point"], 2.0, abs_tol=1e-12)
    # Cell-level R distribution for ukr: [-0.5, 0.5, 1.5, 2.5] -> Q1=0.25, med=1.0, Q3=1.75
    rc = ukr["R_cells"]
    assert rc["n_cells"] == 4
    assert math.isclose(rc["q25"], 0.25, abs_tol=1e-12)
    assert math.isclose(rc["median"], 1.0, abs_tol=1e-12)
    assert math.isclose(rc["q75"], 1.75, abs_tol=1e-12)
    # Negative cell counts
    assert ukr["g_neg_cells"] == 1
    assert ukr["g_ci_neg_cells"] == 1
    assert ukr["d_nll_neg_cells"] == 1
    assert ukr["d_nll_ci_neg_cells"] == 1
    # Ensure equal family weight != model mean (0.425)
    assert not math.isclose(ukr["g"]["family_mean"]["point"], 0.425, abs_tol=1e-6)
    print("SELFTEST: PASS")


def write_csv(path: pathlib.Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        run_selftest()
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_by_model: Dict[str, Dict[Tuple[str, str, str], Dict[int, Dict[str, float]]]] = {}
    model_family: Dict[str, str] = {}
    source_meta: List[Dict[str, str]] = []

    for fam, model, rel_path in POOL_A:
        sha256, d = load_windows_from_git(REPO_ROOT, DATA_COMMIT, rel_path)
        raw_by_model[model] = d
        model_family[model] = fam
        source_meta.append({"family": fam, "model": model, "path": rel_path, "sha256": sha256})

    corpora_res, cell_rows, summary_rows = analyze_dataset(
        raw_by_model, model_family, b_draws=B_DRAWS, seed=SEED, corpora_spec=CORPORA_SPEC
    )

    payload = {
        "schema": 1,
        "data_commit": DATA_COMMIT,
        "pool": "Pool A (19 models, 13 families, excluding Qwen3-8B)",
        "variant": "a",
        "rotation": 0,
        "schemes": list(SCHEMES),
        "bootstrap": {
            "B": B_DRAWS,
            "seed": SEED,
            "method": "3-level hierarchical (families -> models within drawn family -> shared windows); 2-level sensitivity also stored in ci_2level",
            "ci": "95% percentile [2.5, 97.5]",
        },
        "sources": source_meta,
        "corpora": corpora_res,
    }

    (OUT_DIR / "recount_kl_vs_nll.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    write_csv(OUT_DIR / "cells_kl_vs_nll.csv", cell_rows)
    write_csv(OUT_DIR / "summary_kl_vs_nll.csv", summary_rows)
    print(f"DONE: wrote recount_kl_vs_nll.json, cells_kl_vs_nll.csv ({len(cell_rows)} rows), summary_kl_vs_nll.csv ({len(summary_rows)} rows)")


if __name__ == "__main__":
    main()
