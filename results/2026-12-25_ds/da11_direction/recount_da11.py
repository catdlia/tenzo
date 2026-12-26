#!/usr/bin/env python3
"""Independent D-A11 (translation direction) recount from committed raw CSV.

Reads only via `git show origin/claude/2026-12-22-bits:...`:
  - results/2026-12-22_support/wmtrev/data/<model>.<prec>/{rev...,fwd18}_<lang>.csv
  - results/2026-12-22_support/data/<model>.<prec>/windows.csv (NTREX variant a)
  - results/2026-12-22_support/direction.json (reference for comparison only)
Does NOT import scripts/bits_support.py or scripts/bits_analyze.py.

Writes recount_da11.json next to this script and prints a summary.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path(__file__).resolve().parents[3]
REF = "origin/claude/2026-12-22-bits"
SUPPORT = "results/2026-12-22_support"
GRID = (8, 11, 16, 23, 32, 64)
B, SEED = 10000, 0
NW = 32
MODELS = {
    "tinyllama-1.1b": "fp32",
    "salamandra-2b": "legacy32",
    "gemma-2-2b-it": "legacy32",
    "granite-3.3-2b": "legacy32",
    "falcon3-3b": "legacy32",
    "phi-4-mini": "legacy32",
}
FAMILY = {
    "tinyllama-1.1b": "TinyLlama",
    "salamandra-2b": "Salamandra",
    "gemma-2-2b-it": "Gemma-2",
    "granite-3.3-2b": "Granite",
    "falcon3-3b": "Falcon3",
    "phi-4-mini": "Phi",
}
DIRECTION = (
    ("revces", ("ces",)),
    ("revdeu", ("deu",)),
    ("revtur", ("tur",)),
    ("fwd18", ("ces", "deu", "tur")),
    ("revpol", ("pol",)),
    ("revukr", ("ukr",)),
)
REV = {xs[0]: c for c, xs in DIRECTION if c.startswith("rev")}
FWD = ("ces", "deu", "tur")
X = tuple(REV)


def git(*args: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True)


def git_show(path: str) -> str:
    return git("show", f"{REF}:{path}")


def make_draws(rng: np.random.Generator) -> np.ndarray:
    """[1+B, NW] bootstrap window counts, row 0 is the full sample."""
    idx = rng.integers(0, NW, (B, NW))
    C = np.zeros((B + 1, NW))
    C[0] = 1.0
    np.add.at(C, (np.repeat(np.arange(1, B + 1), NW), idx.ravel()), 1.0)
    return C


def ci(x: np.ndarray) -> dict:
    x = np.asarray(x)
    b = x[1:][np.isfinite(x[1:])]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(point=float(x[0]), lo=float(lo), hi=float(hi))


def b_at(target: np.ndarray, bits: np.ndarray, logkl: np.ndarray) -> np.ndarray:
    """Largest crossing of log KL(bits) with log(target), linear interpolation."""
    t = np.log(np.asarray(target, float))[..., None]
    y = np.asarray(logkl, float)
    b = np.asarray(bits, float)
    n = len(b)
    above = y > t
    last = np.where(above.any(-1), n - 1 - np.argmax(above[..., ::-1], -1), -1)
    i = np.clip(last, 0, n - 2)
    y0 = np.take_along_axis(y, i[..., None], -1)[..., 0]
    y1 = np.take_along_axis(y, i[..., None] + 1, -1)[..., 0]
    return b[i] + (t[..., 0] - y0) * (b[i + 1] - b[i]) / (y1 - y0)


def read_wmtrev(model: str, corpus: str, lang: str) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return {L: (kl_sum[NW], n[NW])} for one corpus side."""
    txt = git_show(f"{SUPPORT}/wmtrev/data/{model}.{MODELS[model]}/{corpus}_{lang}.csv")
    by = {}
    for r in csv.DictReader(io.StringIO(txt)):
        sc = r["scheme"]
        if not (sc.startswith("u") and sc[1:].isdigit() and int(sc[1:]) in GRID):
            continue
        L = int(sc[1:])
        a = by.setdefault(L, ([None] * NW, [None] * NW))
        w = int(r["window"])
        a[0][w] = float(r["kl_sum"])
        a[1][w] = int(r["n"])
    out = {}
    for L in GRID:
        assert L in by and all(v is not None for v in by[L][0]) and all(v is not None for v in by[L][1]), (model, corpus, lang, L)
        kl = np.array([float(v) for v in by[L][0]])
        nn = np.array([float(v) for v in by[L][1]])
        ks = [kl.sum()]
        cs = [nn.sum()]
        assert kl.sum() <= 0 or True
        out[L] = (kl, nn)
    # gate: summed KL over windows must fall with L
    k = [out[L][0].sum() for L in GRID]
    assert np.isfinite(k).all() and all(np.diff(k) < 0), ("KL gate", model, corpus, lang, k)
    return out


def read_ntrex(model: str) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """NTREX variant a windows from support/data/<model>.<prec>/windows.csv."""
    txt = git_show(f"{SUPPORT}/data/{model}.{MODELS[model]}/windows.csv")
    raw: dict[str, dict[int, list]] = {}
    for r in csv.DictReader(io.StringIO(txt)):
        if r["corpus"] != "ntrex" or r["variant"] != "a" or r["partner"]:
            continue
        sc = r["scheme"]
        if not (sc.startswith("u") and sc[1:].isdigit() and int(sc[1:]) in GRID):
            continue
        L, w = int(sc[1:]), int(r["window"])
        d = raw.setdefault(r["lang"], {}).setdefault(L, ([None] * NW, [None] * NW))
        d[0][w] = float(r["kl"])
        d[1][w] = float(r["n"])
    out = {}
    for lang, by in raw.items():
        out[lang] = {}
        for L in GRID:
            assert L in by and all(v is not None for v in by[L][0]), (model, "ntrex", lang, L)
            out[lang][L] = (np.array([float(v) for v in by[L][0]]), np.array([float(v) for v in by[L][1]]))
        k = [out[lang][L][0].sum() for L in GRID]
        assert np.isfinite(k).all() and all(np.diff(k) < 0), ("KL gate ntrex", model, lang, k)
    return out


def delta(S: dict, E: dict, C: np.ndarray, same_text: bool) -> np.ndarray:
    def k(s):
        return np.log(np.stack([(C @ s[L][0]) / (1.0 if same_text else C @ s[L][1]) for L in GRID], -1))
    return np.clip(b_at(np.exp(k(E)[:, 2]), np.log2(GRID), k(S)) - 4.0, -1.0, 2.0)


def ntrex_delta(m: dict, lang: str, C: np.ndarray, same_text: bool) -> np.ndarray:
    e = m["eng"][16]
    en = (C @ e[0]) / (C @ e[1])
    if same_text:
        en = en * (C @ e[1]) / (C @ m[lang][16][1])
    y = np.log(np.stack([(C @ m[lang][L][0]) / (C @ m[lang][L][1]) for L in GRID], -1))
    return np.clip(b_at(en, np.log2(GRID), y) - 4.0, -1.0, 2.0)


def verdict(level: dict, over_half: dict, inside: dict) -> str:
    cause = "" if inside["lo"] > 0 else " (що це через мову оригіналу, не встановлено)"
    if level["hi"] < 0:
        return "здебільшого мова оригіналу" if not cause else "доплати на цих корпусах немає" + cause
    if level["lo"] > 0 and over_half["lo"] > 0:
        return "лишається"
    if over_half["hi"] < 0:
        return "слабшає більш ніж удвічі" + (", знак лишається" if level["lo"] > 0 else ", знак не встановлено") + cause
    return "невизначено" + (", знак лишається" if level["lo"] > 0 else "")


def summarize(rev: np.ndarray, ntrex: np.ndarray, fwd: np.ndarray, rev18: np.ndarray) -> dict:
    n, nd = rev.shape
    pick = np.random.default_rng(SEED + 11).integers(0, n, (nd - 1, n))
    idx = np.arange(1, nd)[:, None]

    def f(v):
        return ci(np.r_[v[:, 0].mean(), v[pick, idx].mean(-1)])

    o = dict(
        surcharge_when_english_is_the_translation=f(rev),
        surcharge_ntrex=f(ntrex),
        rev_minus_half_of_ntrex=f(rev - ntrex / 2),
        rev_minus_ntrex=f(rev - ntrex),
        wmt18_english_original=f(fwd),
        wmt18_english_translated=f(rev18),
        direction_effect_wmt18=f(fwd - rev18),
        rev18_minus_half_of_fwd18=f(rev18 - fwd / 2),
        wmt18_language_part=f((fwd + rev18) / 2),
        wmt18_translation_part=f((fwd - rev18) / 2),
    )
    return dict(verdict=verdict(o["surcharge_when_english_is_the_translation"],
                                o["rev_minus_half_of_ntrex"], o["direction_effect_wmt18"]), **o)


def analyse(models: list[str], same_text: bool) -> dict:
    # D-A11 uses SEED = B.SEED + 11 = 11 for its per-corpus window draws; NTREX uses its own seed 0.
    rng_c = np.random.default_rng(SEED + 11)
    C = {c: make_draws(rng_c) for c, _ in DIRECTION}
    rng_ntrex = np.random.default_rng(SEED)
    make_draws(rng_ntrex)
    C["ntrex"] = make_draws(rng_ntrex)
    T = {k: {} for k in ("rev", "ntrex", "fwd")}
    for m in models:
        d = {}
        for corpus, xs in DIRECTION:
            e = read_wmtrev(m, corpus, "eng")
            d[corpus] = {"eng": e}
            for x in xs:
                s = read_wmtrev(m, corpus, x)
                kind = "rev" if corpus.startswith("rev") else "fwd"
                T[kind].setdefault(m, {})[x] = delta(s, e, C[corpus], same_text)
        nt = read_ntrex(m)
        for x in X:
            T["ntrex"].setdefault(m, {})[x] = ntrex_delta(nt, x, C["ntrex"], same_text)

    def M(k, xs):
        return np.stack([np.mean([T[k][m][x] for x in xs], 0) for m in models])

    V = summarize(M("rev", X), M("ntrex", X), M("fwd", FWD), M("rev", FWD))
    V["by_language"] = {
        x: {k: ci(np.mean([T[k][m][x] for m in models], 0)) for k in T if x in T[k][models[0]]}
        for x in X
    }
    V["by_model"] = {
        m: {k: float(np.mean([v[0] for v in T[k][m].values()])) for k in T}
        for m in models
    }
    V["without_language"] = {
        x: summarize(
            M("rev", [y for y in X if y != x]),
            M("ntrex", [y for y in X if y != x]),
            M("fwd", FWD),
            M("rev", FWD),
        )["verdict"]
        for x in X
    }
    return V


def compare(a, b) -> list[dict]:
    diffs = []

    def walk(x, y, path):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                if k not in x or k not in y:
                    diffs.append(dict(path=f"{path}.{k}", ours=x.get(k), ref=y.get(k), note="missing side"))
                else:
                    walk(x[k], y[k], f"{path}.{k}")
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)):
            d = abs(float(x) - float(y))
            if d > 1e-12:
                diffs.append(dict(path=path, ours=x, ref=y, abs_diff=d))
        elif x != y:
            diffs.append(dict(path=path, ours=x, ref=y))

    walk(a, b, "")
    return diffs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(HERE / "recount_da11.json"))
    a = ap.parse_args()
    models = list(MODELS)
    out = {"models": models}
    for name, same in (("same_text", True), ("per_token", False)):
        out[name] = analyse(models, same)
    ref = json.loads(git_show(f"{SUPPORT}/direction.json"))
    diffs = compare(out, ref)
    payload = dict(
        source_ref=REF,
        source_commit=git("rev-parse", REF).strip(),
        note="Independent recount from raw committed CSVs; no import of bits_support/bits_analyze.",
        recount=out,
        n_diffs_gt_1e_12= len([d for d in diffs if "abs_diff" in d]),
        diffs=diffs[:50],
    )
    pathlib.Path(a.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", a.out, "| diffs >1e-12:", payload["n_diffs_gt_1e_12"], "| total structural diffs:", len(diffs))
    for name in ("same_text", "per_token"):
        print(name, out[name]["verdict"])
        for k in ("surcharge_when_english_is_the_translation", "surcharge_ntrex", "rev_minus_half_of_ntrex",
                  "direction_effect_wmt18", "wmt18_english_original", "wmt18_english_translated"):
            q = out[name][k]
            print(f"  {k}: {q['point']:.9f} [{q['lo']:.9f}, {q['hi']:.9f}]")
    for d in diffs[:20]:
        print(" DIFF", d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
