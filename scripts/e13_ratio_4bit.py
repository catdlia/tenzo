#!/usr/bin/env python3
"""Exploratory ratio of UK vs EN 4-bit KV damage, recomputed from committed raw score files.

Numbers here are exploratory: they were known before the pre-registered rules of the bits study and are not verdicts.
Raw score files are read with `git show` from the input branches; only aggregates are written into results/2026-12-20_e13/ratio_4bit/.

Metrics for a model, config and language:
  rel_pct      = 100 * (sum_w NLL_cfg(w) - sum_w NLL_base(w)) / sum_w NLL_base(w)
  dnll_char    = (sum_w NLL_cfg(w) - sum_w NLL_base(w)) / total Unicode chars of the windows   [nats / char]
  dnll_window  = mean_w (NLL_cfg(w) - NLL_base(w))                                              [nats / window]
Ratio = mean over models of UK metric / mean over models of EN metric (and family-balanced variant).
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "2026-12-20_e13" / "ratio_4bit"
SEED = 0
BOOT = 10000
CONFIGS = ["q4_0/q4_0", "f16/q4_0", "q4_0/f16"]
METRICS = ["rel_pct", "dnll_char", "dnll_window"]

SOURCES = {
    "T53": ("origin/claude/2026-12-19-realkv", "results/2026-12-19_realkv/scores/"),
    "survey": ("origin/agent2/2026-12-20-e13", "results/2026-12-19_survey/scores/"),
    "C5": ("origin/claude/2026-12-19-colab", "results/2026-12-19_realkv_large/scores/"),
    "rotoff": ("origin/claude/2026-12-19-ggmlbridge", "results/2026-12-19_ggmlbridge/rotoff/scores/"),
    "e13gpu": ("origin/agent2/2026-12-20-e13", "results/2026-12-20_e13_gpu/scores/"),
}
SOURCE_PRIORITY = {"T53": 0, "C5": 1, "survey": 2, "rotoff": 3, "e13gpu": 4}

FAMILY = {
    "bggpt-gemma-2-9b-it-v1.0": "Gemma-2",
    "gemma-2-9b-it": "Gemma-2",
    "mamaylm-gemma-2-9b-it-v0.1": "Gemma-2",
    "bggpt-gemma-2-27b-it-v1.0": "Gemma-2",
    "gemma-2-27b-it": "Gemma-2",
    "gemma-3-12b-it": "Gemma-3",
    "mamaylm-gemma-3-12b-it-v1.0": "Gemma-3",
    "lapa-12b-pt": "Gemma-3",
    "eurollm-1.7b": "EuroLLM",
    "eurollm-9b-instruct": "EuroLLM",
    "llama-3.1-8b": "Llama-3",
    "llama-3.2-3b": "Llama-3",
    "qwen3-8b-base": "Qwen3",
    "qwen3-8b-base-nobos": "Qwen3",
    "qwen3-1.7b-base": "Qwen3",
    "mistral-7b-v0.3": "Mistral",
    "olmo-2-1124-7b": "OLMo-2",
}

_SHOW_CACHE: dict[tuple[str, str], bytes] = {}


def git_bytes(ref: str, path: str) -> bytes:
    key = (ref, path)
    if key not in _SHOW_CACHE:
        _SHOW_CACHE[key] = subprocess.check_output(["git", "-C", str(ROOT), "show", f"{ref}:{path}"])
    return _SHOW_CACHE[key]


def git_tree_files(ref: str) -> list[str]:
    key = ("__tree__", ref)
    if key not in _SHOW_CACHE:
        _SHOW_CACHE[key] = subprocess.check_output(["git", "-C", str(ROOT), "ls-tree", "-r", "--name-only", ref], text=True).encode()
    return _SHOW_CACHE[key].decode().splitlines()


def parse_score(data: bytes):
    """Return {window_id: NLL sum} from a score file (all tokens, -sum lp)."""
    out = {}
    cur = None
    n = None
    for line in data.decode("utf-8").splitlines():
        if line.startswith("w "):
            _, i, n_, _s = line.split()
            cur, n = int(i), int(n_)
        elif line.startswith("lp ") and cur is not None:
            lp = np.array(line.split()[1:], dtype=np.float64)
            assert len(lp) == n, (cur, len(lp), n)
            out[cur] = float(-lp.sum())
    if not out:
        raise ValueError("empty score file")
    return out


def load_chars():
    f32 = json.loads((ROOT / "results" / "2026-11-24_agent2" / "H3" / "flores_windows_meta.json").read_text(encoding="utf-8"))
    chars32 = {
        "en": [int(w["en_chars"]) for w in f32["windows"]],
        "uk": [int(w["uk_chars"]) for w in f32["windows"]],
    }
    f11 = json.loads((ROOT / "results" / "2026-11-26_agent2" / "H2" / "flores11_meta.json").read_text(encoding="utf-8"))
    chars11 = {}
    for lang in f11["windows"][0]["langs"]:
        chars11[lang] = [int(w["langs"][lang]["chars"]) for w in f11["windows"]]
    return {"flores32": chars32, "flores11": chars11}


def discover():
    """Map (cohort, model, corpus, rot, config, lang) -> (ref, base_path, cfg_path)."""
    found = {}
    old_dirs = {}
    e13_dirs = {}
    for src, (ref, prefix) in SOURCES.items():
        files = [f for f in git_tree_files(ref) if f.startswith(prefix) and f.endswith(".txt")]
        if src != "e13gpu":
            for f in files:
                rel = f[len(prefix):]
                parts = rel.split("/")
                if len(parts) != 3:
                    continue
                corpus, dirname, fname = parts
                if corpus not in ("flores32", "flores11"):
                    continue
                m = None
                import re
                mm = re.match(r"^(?P<model>.+)\.(?P<backend>cpu-avx2-kaggle|cuda-norot|cuda-a100|cpu|cuda)\.(?P<wtype>[^.]+)$", dirname)
                if not mm:
                    continue
                model, backend, wtype = mm.group("model"), mm.group("backend"), mm.group("wtype")
                if wtype.lower() != "q8_0":
                    continue
                cf = re.match(r"^(f16_f16|q4_0_q4_0|f16_q4_0|q4_0_f16)_([a-z]{2,4})\.txt$", fname)
                if not cf:
                    continue
                cfg, lang = cf.group(1), cf.group(2)
                lang = {"eng": "en", "ukr": "uk"}.get(lang, lang)
                rot = "off" if (backend == "cuda-norot" or src == "rotoff" or "/rotoff/" in f) else "on"
                old_dirs[(src, corpus, dirname, rot)] = (ref, prefix + corpus + "/" + dirname, model, backend, wtype)
            continue
        # e13gpu layout: <model>.cuda.q8_0/{na,on,off}/{cfg}_{lang}.txt (no subdir for lang)
        for f in files:
            rel = f[len(prefix):]
            parts = rel.split("/")
            if len(parts) != 3:
                continue
            dirname, sub, fname = parts
            if not dirname.endswith(".cuda.q8_0"):
                continue
            model = dirname[: -len(".cuda.q8_0")]
            cf = re.match(r"^(f16_f16|q4_0_q4_0|f16_q4_0|q4_0_f16)_(eng|ukr|en|uk)\.txt$", fname)
            if not cf:
                continue
            cfg, lang = cf.group(1), cf.group(2)
            lang = {"eng": "en", "ukr": "uk"}.get(lang, lang)
            if sub == "na":
                rot = None
            elif sub in ("on", "off"):
                rot = sub
            else:
                continue
            e13_dirs.setdefault((model, rot, cfg, lang), (ref, prefix + dirname, sub))
    # old sources: base and cfg in same directory
    for (src, corpus, dirname, rot), (ref, base_dir, model, backend, wtype) in old_dirs.items():
        if model.startswith(("qwen2.5", "spectra")):
            continue
        cohort = "old"
        for cfg_file, cname in (("q4_0_q4_0", "q4_0/q4_0"), ("f16_q4_0", "f16/q4_0"), ("q4_0_f16", "q4_0/f16")):
            for lang in (("en", "uk") if corpus == "flores32" else ("en", "uk", "de", "pl", "cs", "bg")):
                base_p = base_dir + f"/f16_f16_{lang}.txt"
                cfg_p = base_dir + f"/{cfg_file}_{lang}.txt"
                if base_p in set(git_tree_files(ref)) and cfg_p in set(git_tree_files(ref)):
                    key = (cohort, model, corpus, rot, cname, lang)
                    old = found.get(key)
                    if old is None or SOURCE_PRIORITY[src] < SOURCE_PRIORITY[old[0]]:
                        found[key] = (src, ref, base_p, cfg_p, backend, wtype)
    # e13gpu: base in na; config in on/off
    for (model, rot, cfg, lang), (ref, dirname, sub) in e13_dirs.items():
        if model.startswith(("qwen2.5", "spectra")):
            continue
        if rot is None or cfg == "f16_f16":
            continue
        cname = {"q4_0_q4_0": "q4_0/q4_0", "f16_q4_0": "f16/q4_0", "q4_0_f16": "q4_0/f16"}.get(cfg)
        if cname is None:
            continue
        suffix = {"en": "eng", "uk": "ukr"}.get(lang, lang)
        base_p = f"results/2026-12-20_e13_gpu/scores/{model}.cuda.q8_0/na/f16_f16_{suffix}.txt"
        cfg_p = f"{dirname}/{sub}/{cfg}_{suffix}.txt"
        if base_p not in set(git_tree_files(ref)) or cfg_p not in set(git_tree_files(ref)):
            continue
        key = ("e13gpu", model, "flores32", rot, cname, lang)
        if key not in found:
            found[key] = ("e13gpu", ref, base_p, cfg_p, "cuda", "q8_0")
    return found


def compute_model_rows(found, chars):
    rows = []
    manifest = {}
    cache_parsed = {}
    for (cohort, model, corpus, rot, cname, lang), (src, ref, base_p, cfg_p, backend, wtype) in sorted(found.items()):
        def parsed(p):
            k = (ref, p)
            if k not in cache_parsed:
                cache_parsed[k] = parse_score(git_bytes(ref, p))
            return cache_parsed[k]
        b = parsed(base_p)
        c = parsed(cfg_p)
        assert sorted(b) == sorted(c), (model, corpus, rot, cname, lang, sorted(b), sorted(c))
        wid = sorted(b)
        base_arr = np.array([b[w] for w in wid], dtype=float)
        cfg_arr = np.array([c[w] for w in wid], dtype=float)
        delta = cfg_arr - base_arr
        ch = np.array(chars[corpus][lang][: len(wid)], dtype=float)
        assert len(ch) == len(wid)
        row = {
            "cohort": cohort, "source": src, "model": model, "family": FAMILY.get(model, "unknown"),
            "corpus": corpus, "rot": rot, "config": cname, "lang": lang,
            "backend": backend, "weights": wtype,
            "n_windows": len(wid), "n_chars": int(ch.sum()), "n_tokens_base": None,
            "base_nll_sum": float(base_arr.sum()), "cfg_nll_sum": float(cfg_arr.sum()),
            "delta_nll_sum": float(delta.sum()),
            "rel_pct": 100.0 * float(delta.sum()) / float(base_arr.sum()),
            "dnll_char": float(delta.sum()) / float(ch.sum()),
            "dnll_window": float(delta.mean()),
            "score_ref": ref, "base_file": base_p, "cfg_file": cfg_p,
        }
        rows.append(row)
        for role, p in (("base", base_p), ("config", cfg_p)):
            manifest[(ref, p)] = {"ref": ref, "path": p, "sha256": hashlib.sha256(git_bytes(ref, p)).hexdigest(), "role": role}
    return rows, list(manifest.values())


def two_sided_sign_p(k: int, n: int) -> float | None:
    if n == 0:
        return None
    p = sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / (2 ** n)
    return float(min(1.0, 2.0 * p))


def summarize_pair(pairs, metric: str, B: int = BOOT, seed: int = SEED):
    """pairs: list of dicts {model, family, en, uk, rel_en...}. Ratio = mean UK / mean EN."""
    pairs = sorted(pairs, key=lambda x: x["model"])
    n = len(pairs)
    en = np.array([p["en"] for p in pairs], dtype=float)
    uk = np.array([p["uk"] for p in pairs], dtype=float)
    mean_en, mean_uk = float(en.mean()), float(uk.mean())
    med_en, med_uk = float(np.median(en)), float(np.median(uk))
    ratio = (mean_uk / mean_en) if mean_en != 0 else None
    median_model_ratio = None
    pos_models = [p for p in pairs if p["en"] > 0]
    if pos_models:
        median_model_ratio = float(np.median([p["uk"] / p["en"] for p in pos_models]))
    ratios_all = []
    for p in pairs:
        if p["en"] != 0:
            ratios_all.append(p["uk"] / p["en"])
    # model bootstrap
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(B, n)) if n else np.zeros((B, 0), dtype=int)
    en_b = en[idx].mean(axis=1) if n else np.array([])
    uk_b = uk[idx].mean(axis=1) if n else np.array([])
    den_ci_model = [float(np.percentile(en_b, 2.5)), float(np.percentile(en_b, 97.5))] if n else [None, None]
    meaningful_model = n > 0 and (den_ci_model[0] > 0 or den_ci_model[1] < 0)
    ratio_ci_model = None
    if n and meaningful_model:
        with np.errstate(divide="ignore", invalid="ignore"):
            r = uk_b / en_b
        r = r[np.isfinite(r)]
        if len(r):
            ratio_ci_model = [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]
    # family bootstrap: equal family means, resample families with replacement, all models of a family together
    fams = sorted({p["family"] for p in pairs})
    fam_en, fam_uk = [], []
    for f in fams:
        fp = [p for p in pairs if p["family"] == f]
        fam_en.append(float(np.mean([p["en"] for p in fp])))
        fam_uk.append(float(np.mean([p["uk"] for p in fp])))
    fam_en, fam_uk = np.array(fam_en), np.array(fam_uk)
    F = len(fams)
    family_balanced_ratio = None
    if F and fam_en.mean() != 0:
        family_balanced_ratio = float(fam_uk.mean() / fam_en.mean())
    den_ci_family = None
    ratio_ci_family = None
    meaningful_family = False
    if F:
        rngf = np.random.default_rng(seed)
        idxf = rngf.integers(0, F, size=(B, F))
        fen_b = fam_en[idxf].mean(axis=1)
        fuk_b = fam_uk[idxf].mean(axis=1)
        den_ci_family = [float(np.percentile(fen_b, 2.5)), float(np.percentile(fen_b, 97.5))]
        meaningful_family = den_ci_family[0] > 0 or den_ci_family[1] < 0
        if meaningful_family:
            with np.errstate(divide="ignore", invalid="ignore"):
                r = fuk_b / fen_b
            r = r[np.isfinite(r)]
            if len(r):
                ratio_ci_family = [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]
    # sign test (UK > EN)
    diffs = uk - en
    k_pos = int(np.sum(diffs > 0))
    n_non_tie = int(np.sum(diffs != 0))
    p_sign = two_sided_sign_p(k_pos, n_non_tie)
    # leave one model out (simple mean ratio)
    loo_models = []
    for p in pairs:
        rest = [q for q in pairs if q["model"] != p["model"]]
        if rest:
            re = np.mean([q["en"] for q in rest])
            ru = np.mean([q["uk"] for q in rest])
            loo_models.append({"dropped": p["model"], "ratio": (float(ru / re) if re != 0 else None),
                               "mean_en": float(re), "mean_uk": float(ru), "n": len(rest)})
    # leave one family out (both family-balanced and simple mean)
    loo_families = []
    for f in fams:
        rest_fams = [x for x in fams if x != f]
        fe = [fam_en[fams.index(x)] for x in rest_fams]
        fu = [fam_uk[fams.index(x)] for x in rest_fams]
        rest = [p for p in pairs if p["family"] != f]
        re = np.mean([q["en"] for q in rest]) if rest else None
        ru = np.mean([q["uk"] for q in rest]) if rest else None
        loo_families.append({
            "dropped": f,
            "family_balanced_ratio": (float(np.mean(fu) / np.mean(fe)) if fe and np.mean(fe) != 0 else None),
            "model_mean_ratio": (float(ru / re) if rest and re != 0 else None),
            "n_models": len(rest),
        })
    return {
        "n_models": n, "models": [p["model"] for p in pairs], "families": fams, "metric": metric,
        "mean_en": mean_en, "mean_uk": mean_uk, "median_en": med_en, "median_uk": med_uk,
        "ratio_mean": ratio,
        "ratio_ci_model_bootstrap": ratio_ci_model,
        "denominator_mean_en_ci_model_bootstrap": den_ci_model,
        "denominator_ci_excludes_zero_model": bool(meaningful_model),
        "ratio_interpretable_model": bool(meaningful_model and ratio is not None),
        "ratio_family_balanced": family_balanced_ratio,
        "ratio_ci_family_bootstrap": ratio_ci_family,
        "denominator_mean_en_ci_family_bootstrap": den_ci_family,
        "denominator_ci_excludes_zero_family": bool(meaningful_family),
        "ratio_interpretable_family": bool(meaningful_family and family_balanced_ratio is not None),
        "median_model_ratio_en_positive": median_model_ratio,
        "n_models_en_positive": len(pos_models), "models_en_not_positive": [p["model"] for p in pairs if p["en"] <= 0],
        "median_all_nonzero_model_ratios": float(np.median(ratios_all)) if ratios_all else None,
        "ratio_of_medians": (med_uk / med_en) if med_en != 0 else None,
        "sign_uk_gt_en": {"k": k_pos, "n_non_tie": n_non_tie, "ties": n - n_non_tie,
                          "share": (k_pos / n_non_tie) if n_non_tie else None, "two_sided_p": p_sign},
        "leave_one_model_out": loo_models,
        "leave_one_family_out": loo_families,
    }


def pair_metrics(rows, cohort, corpus, rot, config, lang="uk"):
    """Build pairs of EN vs `lang` values per model for one cohort/corpus/rot/config."""
    by = {}
    for r in rows:
        if r["cohort"] != cohort or r["corpus"] != corpus or r["rot"] != rot or r["config"] != config:
            continue
        if r["lang"] not in ("en", lang):
            continue
        by.setdefault(r["model"], {"model": r["model"], "family": r["family"]})[r["lang"]] = r
    pairs = []
    for m, d in by.items():
        if "en" not in d or lang not in d:
            continue
        if lang == "en":
            continue
        rec = {"model": m, "family": d[lang]["family"]}
        for k in METRICS:
            rec[f"en_{k}"] = d["en"][k]
            rec[f"{lang}_{k}"] = d[lang][k]
        pairs.append(rec)
    if not pairs:
        return []
    out = []
    for metric in METRICS:
        ps = [{"model": p["model"], "family": p["family"], "en": p[f"en_{metric}"], "uk": p[f"{lang}_{metric}"]} for p in pairs]
        out.append(summarize_pair(ps, metric, B=BOOT, seed=SEED))
    return out


def flat_summary(summary, primary=True, context=None):
    out = dict(context or {})
    out.update({
        "primary": primary, "metric": summary["metric"], "n_models": summary["n_models"],
        "mean_en": summary["mean_en"], "mean_uk": summary["mean_uk"],
        "ratio_mean": summary["ratio_mean"],
        "ratio_ci_lo": summary["ratio_ci_model_bootstrap"][0] if summary["ratio_ci_model_bootstrap"] else None,
        "ratio_ci_hi": summary["ratio_ci_model_bootstrap"][1] if summary["ratio_ci_model_bootstrap"] else None,
        "den_en_lo": summary["denominator_mean_en_ci_model_bootstrap"][0],
        "den_en_hi": summary["denominator_mean_en_ci_model_bootstrap"][1],
        "denominator_ci_excludes_zero": summary["denominator_ci_excludes_zero_model"],
        "ratio_interpretable": summary["ratio_interpretable_model"],
        "ratio_family_balanced": summary["ratio_family_balanced"],
        "ratio_family_ci_lo": summary["ratio_ci_family_bootstrap"][0] if summary["ratio_ci_family_bootstrap"] else None,
        "ratio_family_ci_hi": summary["ratio_ci_family_bootstrap"][1] if summary["ratio_ci_family_bootstrap"] else None,
        "den_family_excludes_zero": summary["denominator_ci_excludes_zero_family"],
        "median_model_ratio": summary["median_model_ratio_en_positive"],
        "ratio_of_medians": summary["ratio_of_medians"],
        "sign_k": summary["sign_uk_gt_en"]["k"], "sign_n": summary["sign_uk_gt_en"]["n_non_tie"],
        "sign_share": summary["sign_uk_gt_en"]["share"], "sign_p": summary["sign_uk_gt_en"]["two_sided_p"],
    })
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    chars = load_chars()
    found = discover()
    rows, manifest = compute_model_rows(found, chars)

    # detail csv
    detail_fields = ["cohort", "source", "model", "family", "corpus", "rot", "config", "lang", "backend", "weights",
                     "n_windows", "n_chars", "base_nll_sum", "cfg_nll_sum", "delta_nll_sum",
                     "rel_pct", "dnll_char", "dnll_window", "score_ref", "base_file", "cfg_file"]
    with (OUT / "model_language_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=detail_fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    with (OUT / "used_score_files.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["ref", "path", "sha256", "role"])
        w.writeheader(); w.writerows(sorted(manifest, key=lambda r: (r["ref"], r["path"])))

    source_heads = {}
    for src, (ref, _prefix) in SOURCES.items():
        try:
            source_heads[src] = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", ref], text=True).strip()
        except subprocess.CalledProcessError:
            source_heads[src] = None
    result = {
        "status": "exploratory",
        "warning": ("Calculated after the bits PLAN was pre-registered (commit ef2fc59, 22.12 01:45) but before any bits "
                    "data existed; for the bits study this is a known pre-data result, not an independent confirmation, "
                    "and must be disclosed in any bits verdict. This is not a verdict and does not replace E13 S2/Q2."),
        "source": "raw committed score files read with git show; tables are not used as input",
        "source_heads": source_heads,
        "bootstrap_reps": BOOT, "seed": SEED,
        "excluded_model_prefixes": ["qwen2.5", "spectra"],
        "family_map": FAMILY,
        "configs": CONFIGS,
        "metrics": {
            "rel_pct": "100 * sum_w (NLL_cfg-NLL_base) / sum_w NLL_base",
            "dnll_char": "sum_w (NLL_cfg-NLL_base) / sum Unicode chars",
            "dnll_window": "mean_w (NLL_cfg-NLL_base)",
        },
        "comparisons": {},
    }
    # primary old cohort FLORES32 (en vs uk) by config and rot
    for rot in ("on", "off"):
        for config in CONFIGS:
            key = f"old|{rot}|{config}"
            result["comparisons"][key] = pair_metrics(rows, "old", "flores32", rot, config, "uk")
    # e13gpu new cohort separately (2 models)
    for rot in ("on", "off"):
        for config in CONFIGS:
            key = f"e13gpu|{rot}|{config}"
            result["comparisons"][key] = pair_metrics(rows, "e13gpu", "flores32", rot, config, "uk")

    # coordinator reproduction checks (simple model sets, raw scores)
    coord = {}
    # old on/off all non-qwen2.5 non-spectra
    for label, cohort, rot, config, metric in [
        ("old_on_all", "old", "on", "q4_0/q4_0", "rel_pct"),
        ("old_off_all", "old", "off", "q4_0/q4_0", "rel_pct"),
    ]:
        summ = pair_metrics(rows, cohort, "flores32", rot, config, "uk")
        s = [x for x in summ if x["metric"] == metric][0]
        coord[label] = {"n_models": s["n_models"], "mean_en": s["mean_en"], "mean_uk": s["mean_uk"],
                        "ratio": s["ratio_mean"], "models": s["models"]}
    # drop qwen3-8b-base or -nobos explicitly on rel_pct q4_0/q4_0
    for rot in ("on", "off"):
        pairs_all = []
        by = {}
        for r in rows:
            if r["cohort"] == "old" and r["corpus"] == "flores32" and r["rot"] == rot and r["config"] == "q4_0/q4_0" and r["lang"] in ("en", "uk"):
                by.setdefault(r["model"], {"model": r["model"], "family": r["family"]})[r["lang"]] = r
        for m, d in by.items():
            if "en" in d and "uk" in d:
                pairs_all.append({"model": m, "family": d["uk"]["family"], "en": d["en"]["rel_pct"], "uk": d["uk"]["rel_pct"]})
        for name, drop in [("drop_qwen3_base", "qwen3-8b-base"), ("drop_qwen3_nobos", "qwen3-8b-base-nobos"),
                           ("drop_both_qwen3", None)]:
            if name == "drop_both_qwen3":
                ps = [p for p in pairs_all if p["model"] not in ("qwen3-8b-base", "qwen3-8b-base-nobos")]
            else:
                ps = [p for p in pairs_all if p["model"] != drop]
            me = float(np.mean([p["en"] for p in ps])); mu = float(np.mean([p["uk"] for p in ps]))
            coord[f"old_{rot}_rel_pct_{name}"] = {"n_models": len(ps), "mean_en": me, "mean_uk": mu,
                                                   "ratio": mu / me if me else None,
                                                   "dropped": drop, "models": sorted(p["model"] for p in ps)}
    result["coordinator_reproduction"] = coord

    # flores11 other languages (old cohort only; raw flores11 files)
    f11_langs = sorted({r["lang"] for r in rows if r["cohort"] == "old" and r["corpus"] == "flores11"} - {"en"})
    f11 = {}
    for rot in ("on", "off"):
        for config in CONFIGS:
            for lang in f11_langs:
                key = f"old|{rot}|{config}|flores11|{lang}"
                summ = pair_metrics(rows, "old", "flores11", rot, config, lang)
                if any(s["n_models"] for s in summ):
                    f11[key] = summ
    result["flores11_other_languages"] = f11

    # flat summary csv
    flat_rows = []
    for key, summ_list in result["comparisons"].items():
        cohort, rot, config = key.split("|", 2)
        for s in summ_list:
            flat_rows.append(flat_summary(s, context={"cohort": cohort, "rot": rot, "config": config, "lang": "uk"}))
    for key, summ_list in f11.items():
        cohort, rot, config, _corpus, lang = key.split("|")
        for s in summ_list:
            flat_rows.append(flat_summary(s, primary=False, context={"cohort": cohort, "rot": rot, "config": config, "lang": lang}))
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["primary", "cohort", "rot", "config", "lang", "metric", "n_models", "mean_en", "mean_uk", "ratio_mean",
                  "ratio_ci_lo", "ratio_ci_hi", "den_en_lo", "den_en_hi", "denominator_ci_excludes_zero", "ratio_interpretable",
                  "ratio_family_balanced", "ratio_family_ci_lo", "ratio_family_ci_hi", "den_family_excludes_zero",
                  "median_model_ratio", "ratio_of_medians", "sign_k", "sign_n", "sign_share", "sign_p"]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(flat_rows)
    loo_m_rows, loo_f_rows = [], []
    for key, summ_list in result["comparisons"].items():
        cohort, rot, config = key.split("|", 2)
        for s in summ_list:
            for x in s["leave_one_model_out"]:
                loo_m_rows.append({"cohort": cohort, "corpus": "flores32", "rot": rot, "config": config, "lang": "uk",
                                   "metric": s["metric"], **x})
            for x in s["leave_one_family_out"]:
                loo_f_rows.append({"cohort": cohort, "corpus": "flores32", "rot": rot, "config": config, "lang": "uk",
                                   "metric": s["metric"], **x})
    with (OUT / "leave_one_model_out.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["cohort", "corpus", "rot", "config", "lang", "metric", "dropped", "ratio", "mean_en", "mean_uk", "n"])
        w.writeheader(); w.writerows(loo_m_rows)
    with (OUT / "leave_one_family_out.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["cohort", "corpus", "rot", "config", "lang", "metric", "dropped",
                                          "family_balanced_ratio", "model_mean_ratio", "n_models"])
        w.writeheader(); w.writerows(loo_f_rows)
    (OUT / "summary.json").write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(rows)} model-language rows, {len(manifest)} score files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
