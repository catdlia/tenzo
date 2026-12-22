#!/usr/bin/env python3
"""Rules D1-D5 of results/2026-12-22_support/PLAN.md: delta against the declared languages of a model and against language adaptation.

    python scripts/bits_support.py            reads results/2026-12-22_{bits,support}/data, writes results/2026-12-22_support/{delta.csv, verdicts.json}
    python scripts/bits_support.py selftest   synthetic deltas with a known answer, false positives of D1
"""
import csv
import json
import sys

import numpy as np

import bits_analyze as A

OUT = A.RES.parent / "2026-12-22_support"
LANGS = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell")
CARD = dict(zip(LANGS, ("DE", "CS", "PL", "BG", "UK", "TR", "EL")))
GRID = (8, 11, 16, 23, 32, 64)
B, SEED, NPERM = 10000, 0, 100000
# measured name -> row of LANG_SUPPORT.csv
CARD_NAME = {"granite-3.3-2b": "Granite-3.3-2B", "granite-3.3-8b": "Granite-3.3-8B", "smollm3-3b": "SmolLM3-3B", "llama-3.2-1b": "Llama-3.2-1B", "llama-3.2-3b": "Llama-3.2-3B", "llama-3.1-8b": "Llama-3.1-8B",
             "phi-4-mini": "Phi-4-mini", "salamandra-2b": "Salamandra-2B", "falcon3-3b": "Falcon3-3B", "olmo-2-1b": "OLMo-2-1B", "eurollm-1.7b": "EuroLLM-1.7B", "gemma-3-4b-pt": "Gemma-3-4B", "qwen3-1.7b": "Qwen3-1.7B",
             "qwen2.5-0.5b": "Qwen2.5-0.5B", "qwen2.5-1.5b": "Qwen2.5-1.5B", "teuken-7b": "Teuken-7B", "aya-expanse-8b": "Aya-Expanse-8B"}
SEEN = {(m, x) for m in ("smollm3-3b", "llama-3.2-3b", "gemma-3-4b-pt", "eurollm-1.7b", "qwen3-1.7b") for x in ("ukr", "deu")} | {("qwen2.5-0.5b", "ukr")}


def delta16(m, corpus, lang, C, per_text=False):
    """[draws] delta at KL_EN(L=16), rotation 0, the common grid; clipped to the measured range [-1, 2]. Second value: the point is outside the grid."""
    n, kl = A.SUMS.index("n"), A.SUMS.index("kl")
    S = lambda g, L: m.S.get((corpus, "a", g, "", f"u{L}"))
    lv = [L for L in GRID if S(lang, L) is not None]
    en = (C @ S("eng", 16)[kl]) / (C @ S("eng", 16)[n])
    if per_text:
        en = en * (C @ S("eng", 16)[n]) / (C @ S(lang, 16)[n])
    y = np.log(np.stack([(C @ S(lang, L)[kl]) / (C @ S(lang, L)[n]) for L in lv], -1))
    b, ex = A.b_at(en, np.log2(lv), y)
    return np.clip(b - 4, -1, 2), bool(ex[0])


def fam_mean(vals, fam):
    """vals [models, ...] -> mean over models of a family, then over families."""
    fam = np.asarray(fam)
    return np.mean([vals[fam == f].mean(0) for f in sorted(set(fam))], 0)


def boot(vals, fam, seed=SEED + 1):
    """vals [models, 1 + B]: column 0 is the full sample. Families are resampled, windows are already resampled in the columns."""
    fam = np.asarray(fam)
    F = np.stack([vals[fam == f].mean(0) for f in sorted(set(fam))])
    pick = np.random.default_rng(seed).integers(0, len(F), (vals.shape[1] - 1, len(F)))
    out = np.concatenate([[F[:, 0].mean()], np.take_along_axis(F[:, 1:].T, pick, 1).mean(1)])
    return dict(A.ci(out), families=len(F), models=len(vals))


def d1(D, lab, fam, langs=LANGS, seed=SEED):
    """D {model: {lang: [1 + B]}}, lab {model: {lang: 0/1}}. None when no model qualifies."""
    ms = [m for m in D if m in lab and all(x in D[m] for x in langs) and 0 < sum(lab[m][x] for x in langs) < len(langs)]
    if not ms:
        return None
    X = np.stack([np.stack([D[m][x] for x in langs]) for m in ms])                      # models, langs, draws
    Y = np.array([[lab[m][x] for x in langs] for m in ms], bool)
    diff = lambda x, y: (x * ~y).sum(-1) / (~y).sum(-1) - (x * y).sum(-1) / y.sum(-1)
    v = np.stack([diff(X[i].T, Y[i]) for i in range(len(ms))])
    f = [fam[m] for m in ms]
    r = dict(boot(v, f), by_model={m: float(v[i, 0]) for i, m in enumerate(ms)})
    rng = np.random.default_rng(seed + 2)
    perm = np.stack([diff(X[i, :, 0][None], rng.permuted(np.tile(Y[i], (NPERM, 1)), axis=1)) for i in range(len(ms))])
    r["p_perm"] = float((1 + (fam_mean(perm, f) >= r["point"] - 1e-12).sum()) / (1 + NPERM))
    ok = r["models"] >= 6 and r["families"] >= 4
    v = "спростовано" if r["hi"] < 0.05 else "підтверджено" if r["lo"] > 0 and r["p_perm"] < 0.01 else "невизначено"
    r["verdict"] = v if ok else f"проміжний ({r['models']} моделей, {r['families']} родин): {v}"
    return r


def ols(y, X):
    return np.linalg.lstsq(X, y, rcond=None)[0]


def d1_language(D, lab, fam):
    """Exploratory: delta ~ model + language + declared; bootstrap over models. Uses every model with a full 0/1 row (all-0 and all-1 models carry the language effect)."""
    ms = [m for m in D if m in lab and all(x in D[m] for x in LANGS)]
    P = [(m, x) for m in ms for x in LANGS]
    if len(ms) < 3:
        return None

    def fit(sel, w):
        rows = [(i, x) for i, m in enumerate(sel) for x in LANGS]
        X = np.zeros((len(rows), len(sel) + 7))
        y = np.empty(len(rows))
        for r, (i, x) in enumerate(rows):
            X[r, i] = 1
            j = LANGS.index(x)
            if j:
                X[r, len(sel) + j - 1] = 1
            X[r, -1] = lab[sel[i]][x]
            y[r] = D[sel[i]][x][w]
        c, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
        return c[-1] if rank == X.shape[1] else np.nan
    rng = np.random.default_rng(SEED + 3)
    b = [fit(ms, 0)] + [fit([ms[i] for i in rng.integers(0, len(ms), len(ms))], 1 + k) for k in range(2000)]
    return dict(A.ci(np.array(b)), models=len(ms), pairs=len(P), rank_deficient_share=float(np.isnan(b[1:]).mean()))
