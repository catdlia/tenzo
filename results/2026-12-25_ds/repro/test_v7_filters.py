#!/usr/bin/env python3
"""Read-only checks of the explicit v7 filters needed when `bits` pin is raised to 8b8fc5e7.

Reads ONLY via `git show 8b8fc5e7` (never modifies release/ or paper/):
  1. `section_e._d2` WMT24++ filter: without a filter the updated data would admit the two
     Llama-2 pairs (they have only deu/eng/pol on WMT24++), giving 10 pairs instead of 8;
     requiring all 7 verdict languages in both models gives exactly 8 WMT24++ pairs
     (and 11 NTREX pairs, matching d2_eleven.json).
  2. `ms_a11` filter: at 8b8fc5e7 falcon3-3b and phi-4-mini gained WMT24++ (8 languages), so
     the raw A11 eligibility grows from 5 to 7 models; an explicit legacy filter (the five
     paper models) gives 5, and raw = legacy5 + {falcon3-3b-base, phi-4-mini-instruct}.

Prints PASS/FAIL checks and RESULT; exit 0 iff all pass.
"""
from __future__ import annotations

import collections
import csv
import io
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
REF = "8b8fc5e7"
LANGS = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell")
LANG_CODE = {"DE": "deu", "CS": "ces", "PL": "pol", "BG": "bul", "UK": "ukr", "TR": "tur", "EL": "ell"}
V7_POOL_A_EXCLUDES = {
    "llama-2-7b-hf", "occiglot-7b-de-en", "qwen3-8b-base",
    "qra-7b", "leo-hessianai-7b", "bggpt-7b-instruct-v0.2",
}
# Explicit legacy A11 set from the paper (5 models with both corpora); falcon3-3b and
# phi-4-mini became eligible only after 744cfe79 added their WMT24++ windows.
A11_LEGACY_MODELS = {
    "gemma-2-2b-it", "gemma-2-9b-it", "gemma-3-4b-it", "mistral-7b-v0.1",
    "tinyllama-1.1b-intermediate-step-1431k-3t",
}
A11_NEW_WMT = {"falcon3-3b-base", "phi-4-mini-instruct"}
D2_REQUIRED_LANGS = 7


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True)


def norm(repo: str) -> str:
    return repo.split("/")[-1].lower().replace("meta-", "")


def load_support_models() -> dict:
    tree = git("ls-tree", "-r", "--name-only", REF,
               "results/2026-12-22_support/data", "results/2026-12-22_bits/data").splitlines()
    out = {}
    for p in tree:
        if not p.endswith("/windows.csv"):
            continue
        d = p.rsplit("/", 1)[0]
        if any(x in d for x in (".rot1", ".rot2", ".rotpre")):
            continue
        meta = json.loads(git("show", f"{REF}:{d}/meta.json"))
        repo = meta.get("repo")
        if not repo:
            continue
        key = norm(repo)
        if key in out:
            continue
        runs = set(meta.get("runs", {}).keys())
        out[key] = dict(family=meta.get("family"), repo=repo, runs=runs)
    return out


def corpus_langs(model: dict, corpus: str) -> set[str]:
    pref = corpus + "_"
    return {k[len(pref):] for k in model["runs"] if k.startswith(pref)}


def load_pairs(models: dict, adapted: set[str]):
    txt = git("show", f"{REF}:results/2026-12-22_support/ADAPT_PAIRS.csv")
    pairs = []
    for r in csv.DictReader(io.StringIO(txt)):
        if r["tier"] != "main":
            continue
        b = next((x for x in (norm(r["base_repo"]), norm(r["base_open_mirror"] or "-")) if x in models), None)
        q = norm(r["adapted_repo"])
        if b is None or q not in models:
            continue
        pairs.append(dict(base=b, adapted=q, lang=r["lang"], taught=r["adapted_repo"]))
    return pairs


def pair_langs(model: dict, corpus: str) -> set[str]:
    # Verdict languages (DE, CS, PL, BG, UK, TR, EL) only.
    return {x for x in corpus_langs(model, corpus) if x in LANGS}


def d2_select(pairs, models, corpus, *, require_all_langs=False, exclude_bases=(), non_gemma_only=False):
    selected = []
    for p in pairs:
        b, q, l = p["base"], p["adapted"], LANG_CODE.get(p["lang"], p["lang"].lower())
        if b in exclude_bases:
            continue
        if non_gemma_only and b.startswith("gemma-"):
            continue
        bl = pair_langs(models[b], corpus)
        ql = pair_langs(models[q], corpus)
        common = bl & ql
        taught = {"cs", "bg", "ukr"} if "pllum" in p["taught"].lower() else set()
        if l not in common:
            continue
        others = [k for k in LANGS if k != l and k not in taught and k in common]
        if not others:
            continue
        if require_all_langs and not (set(LANGS) <= (bl & ql)):
            continue
        selected.append(p)
    return selected


def a11_eligible(models: dict, adapted: set[str], extra_exclude: set[str] | None = None):
    extra_exclude = extra_exclude or set()
    pool_a = [m for m, v in models.items() if v["family"] != "Qwen2.5" and m not in adapted
              and m not in V7_POOL_A_EXCLUDES and m not in extra_exclude]
    elig = []
    for m in pool_a:
        ok = all(set(LANGS) <= corpus_langs(models[m], c) for c in ("ntrex", "wmt24pp"))
        if ok:
            elig.append(m)
    return sorted(pool_a), sorted(elig)


def main() -> int:
    checks = []

    def rec(name, cond, info=""):
        checks.append((name, bool(cond), info))
        print(f"check {name}: {'ok' if cond else 'FAIL'} {info}", flush=True)

    models = load_support_models()
    adapt_txt = git("show", f"{REF}:results/2026-12-22_support/ADAPT_PAIRS.csv")
    adapted = {norm(r["adapted_repo"]) for r in csv.DictReader(io.StringIO(adapt_txt))}
    pairs = load_pairs(models, adapted)
    rec("pairs_loaded_11_main", len(pairs) == 11 and all(p["base"] in models and p["adapted"] in models for p in pairs),
        len(pairs))

    # ---- section_e._d2 WMT24++ filter ----
    ntrex_all = d2_select(pairs, models, "ntrex")
    wmt_naive = d2_select(pairs, models, "wmt24pp")
    wmt_filtered = d2_select(pairs, models, "wmt24pp", require_all_langs=True)
    ntrex_filtered = d2_select(pairs, models, "ntrex", require_all_langs=True)
    rec("d2_ntrex_11_pairs", len(ntrex_all) == 11 and len(ntrex_filtered) == 11, len(ntrex_all))
    rec("d2_wmt_naive_would_be_10", len(wmt_naive) == 10, len(wmt_naive))
    rec("d2_wmt_explicit_7lang_filter_is_8", len(wmt_filtered) == 8 and len(ntrex_filtered) == 11,
        (len(wmt_filtered), len(ntrex_filtered)))
    rec("d2_wmt_filtered_touches_no_llama2",
        all("llama-2" not in p["base"] and "llama-2" not in p["adapted"] for p in wmt_filtered))
    rec("d2_wmt_filtered_no_legacy_need", len(wmt_filtered) == len(wmt_naive) - 2, len(wmt_filtered))
    # closed d2 JSON agrees
    d2b = json.loads(git("show", f"{REF}:results/2026-12-22_support/d2_beside.json"))
    d2e = json.loads(git("show", f"{REF}:results/2026-12-22_support/d2_eleven.json"))
    rec("closed_d2_wmt8_ntrex11",
        d2b["wmt24pp | all"]["did"]["models"] == 8 and d2e["eleven_pairs"]["pairs"] == 11,
        (d2b["wmt24pp | all"]["did"]["models"], d2e["eleven_pairs"]["pairs"]))

    # ---- ms_a11 5 vs 7 ----
    pool_raw, elig_raw = a11_eligible(models, adapted)
    pool_legacy, elig_legacy = a11_eligible(models, adapted, extra_exclude=A11_NEW_WMT)
    rec("pool_a_explicit_excludes_19", len(pool_raw) == 19, len(pool_raw))
    rec("ms_a11_raw_is_7", len(elig_raw) == 7, len(elig_raw))
    rec("ms_a11_explicit_legacy_filter_is_5",
        len(elig_legacy) == 5 and set(elig_legacy) == A11_LEGACY_MODELS, sorted(elig_legacy))
    rec("ms_a11_raw_adds_only_falcon3_phi",
        set(elig_raw) - set(elig_legacy) == A11_NEW_WMT, sorted(set(elig_raw) - set(elig_legacy)))
    rec("a11_new_models_have_wmt8",
        all(len(pair_langs(models[m], "wmt24pp")) == 7 and "eng" in corpus_langs(models[m], "wmt24pp")
            for m in A11_NEW_WMT), [(m, len(pair_langs(models[m], "wmt24pp"))) for m in sorted(A11_NEW_WMT)])
    rec("a11_legacy_models_no_wmt_change",
        all(set(LANGS) <= corpus_langs(models[m], "wmt24pp") and set(LANGS) <= corpus_langs(models[m], "ntrex")
            for m in A11_LEGACY_MODELS))

    ok = all(c[1] for c in checks)
    print(f"RESULT: {'PASS' if ok else 'FAIL'} ({sum(c[1] for c in checks)}/{len(checks)} checks)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
