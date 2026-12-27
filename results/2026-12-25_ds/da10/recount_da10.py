#!/usr/bin/env python3
"""Independent D-A10 recount (own code; no imports of bits_da10.py / bits_analyze.py / bits_support.py).

Data: results/2026-12-22_support/da10/kv/<model>.cuda/ntrexkv_<lang>.csv at claude/2026-12-22-bits @7f46b64b:
6 models, 32 NTREX windows x 8 languages, schemes q4_0 and q4_0_norot.
Simulator delta_cache(u16): results/2026-12-22_support/data/<model>.*/windows.csv at the same commit.
Equal-noise control: results/2026-12-22_support/iso/<model>.*/ntrexiso_<lang>.csv.

Rule: results/2026-12-24_agy/PLAN_DA10.md @73f51d2e, applied separately to q4_0 and q4_0_norot:
  delta = clip(0.5*log2(KL_lang/KL_eng), -1, 2);
  r = mean over models of Pearson(delta_kv, delta_cache) over 7 non-English languages;
  95% CI by hierarchical bootstrap: 10000 draws, families then windows, same seeds/samples as bits_gguf
  (window draws: default_rng(0), two draws() calls, use the second; model/family resample: default_rng(6));
  Spearman per model on draw 0; r_different_windows = mean of even-kv vs odd-cache and odd-kv vs even-cache;
  refuted if hi < 0.5; confirmed if lo > 0.5, Spearman > 0 in >=5/6, r_different_windows > 0.5; else undetermined.
"""
from __future__ import annotations

import csv
import io
import json
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
HERE = pathlib.Path(__file__).resolve().parent
REF = "7f46b64b"
LANGS = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell")
ALL = ("eng",) + LANGS
GRID = (8, 11, 16, 23, 32, 64)
B, SEED = 10000, 0
SIX = ("falcon3-3b", "gemma-2-2b-it", "granite-3.3-2b", "phi-4-mini", "salamandra-2b", "tinyllama-1.1b")
PRECISION = {"tinyllama-1.1b": "fp32"}
SCHEMES = ("q4_0", "q4_0_norot")


def show(path: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REF}:{path}"], text=True)


def sim_dir(model: str) -> str:
    return f"results/2026-12-22_support/data/{model}.{PRECISION.get(model, 'legacy32')}"


def iso_dir(model: str) -> str:
    return f"results/2026-12-22_support/iso/{model}.{PRECISION.get(model, 'legacy32')}"


def kv_dir(model: str) -> str:
    return f"results/2026-12-22_support/da10/kv/{model}.cuda"


def draws(rng, nw=32, b=B):
    idx = rng.integers(0, nw, (b, nw))
    C = np.zeros((b + 1, nw), dtype=float)
    C[0] = 1.0
    np.add.at(C, (np.repeat(np.arange(1, b + 1), nw), idx.ravel()), 1.0)
    return C


def bootstrap_C():
    rng = np.random.default_rng(SEED)
    draws(rng)
    return draws(rng)


def b_at(target, bits, logkl):
    """Exact linear interpolation of the largest crossing of log KL(b) over target (bits ascending)."""
    t = np.log(np.asarray(target, float))[..., None]
    y = np.asarray(logkl, float)
    b = np.asarray(bits, float)
    n = len(b)
    above = y > t
    last = np.where(above.any(-1), n - 1 - np.argmax(above[..., ::-1], -1), -1)
    i = np.clip(last, 0, n - 2)
    y0 = np.take_along_axis(y, i[..., None], -1)[..., 0]
    y1 = np.take_along_axis(y, i[..., None] + 1, -1)[..., 0]
    out = b[i] + (t[..., 0] - y0) * (b[i + 1] - b[i]) / (y1 - y0)
    return out, (last < 0) | (last > n - 2)


def load_engine(model: str, scheme: str):
    out = {}
    for lang in ALL:
        rows = list(csv.DictReader(io.StringIO(show(f"{kv_dir(model)}/ntrexkv_{lang}.csv"))))
        rows = [r for r in rows if r["scheme"] == scheme]
        rows.sort(key=lambda r: int(r["window"]))
        assert [int(r["window"]) for r in rows] == list(range(32)), (model, scheme, lang)
        out[lang] = dict(kl=np.array([float(r["kl_sum"]) for r in rows]),
                         n=np.array([float(r["n"]) for r in rows]))
    return out


def load_sim(model: str):
    rows = list(csv.DictReader(io.StringIO(show(f"{sim_dir(model)}/windows.csv"))))
    S = {}
    for r in rows:
        if r["corpus"] != "ntrex" or r["variant"] != "a" or r["partner"] != "":
            continue
        key = (r["lang"], r["scheme"])
        S.setdefault(key, {})[int(r["window"])] = (float(r["n"]), float(r["kl"]), float(r["dh"]))
    out = {}
    for (lang, scheme), byw in S.items():
        ws = sorted(byw)
        assert ws == list(range(32)), (model, lang, scheme, len(ws))
        out[lang, scheme] = dict(n=np.array([byw[w][0] for w in ws]),
                                 kl=np.array([byw[w][1] for w in ws]),
                                 dh=np.array([byw[w][2] for w in ws]))
    return out


def delta_cache(sim, lang: str, C):
    """Simulator delta_cache(u16) via delta16 interpolation (same cache windows as D-A7/D-A9)."""
    lv = [L for L in GRID if (lang, f"u{L}") in sim]
    en = (C @ sim["eng", "u16"]["kl"]) / (C @ sim["eng", "u16"]["n"])
    y = np.log(np.stack([(C @ sim[lang, f"u{L}"]["kl"]) / (C @ sim[lang, f"u{L}"]["n"]) for L in lv], -1))
    b, ex = b_at(en, np.log2(lv), y)
    return np.clip(b - 4.0, -1.0, 2.0), ex


def engine_delta(kv, lang: str, C):
    ml = (C @ kv[lang]["kl"]) / (C @ kv[lang]["n"])
    me = (C @ kv["eng"]["kl"]) / (C @ kv["eng"]["n"])
    return np.clip(0.5 * np.log2(ml / me), -1.0, 2.0)


def half_log(num, den):
    return np.clip(0.5 * np.log2(num / den), -1.0, 2.0)


def load_iso(model: str):
    S = {}
    for lang in ALL:
        rows = list(csv.DictReader(io.StringIO(show(f"{iso_dir(model)}/ntrexiso_{lang}.csv"))))
        per = {}
        for r in rows:
            eps = float(r["scheme"][3:])
            per.setdefault(eps, {})[int(r["window"])] = (float(r["kl_sum"]), float(r["n"]))
        eps = sorted(per)
        out = {}
        for e in eps:
            ws = sorted(per[e])
            assert ws == list(range(32)), (model, lang, e)
            out[e] = (np.array([per[e][w][0] for w in ws]), np.array([per[e][w][1] for w in ws]))
        S[lang] = out
    return S


def equal_noise(sim, iso, C):
    """Equal-relative-noise control: extra bits vs the noise English really gets at L=16."""
    eps = sorted(iso["eng"])
    bits = np.array([-0.5 * np.log2(k) for k in eps[::-1]])
    curve = lambda x: np.log(np.stack([(C @ iso[x][k][0]) / (C @ iso[x][k][1]) for k in eps[::-1]], -1))
    s = sim["eng", "u16"]
    at = -0.5 * np.log2((C @ s["dh"]) / (C @ s["n"]))
    ye = curve("eng")
    j = np.clip(np.searchsorted(bits, at) - 1, 0, len(bits) - 2)
    w0 = (at - bits[j]) / (bits[j + 1] - bits[j])
    row = np.arange(len(C))
    ref = np.exp(ye[row, j] * (1.0 - w0) + ye[row, j + 1] * w0)
    return {x: np.clip(b_at(ref, bits, curve(x))[0] - at, -1.0, 2.0) for x in LANGS}


def corr_last(a, b):
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def order(W, K, seed=SEED + 6):
    r = corr_last(np.moveaxis(W, 1, -1), np.moveaxis(K, 1, -1))
    n, nd = r.shape
    pick = np.random.default_rng(seed).integers(0, n, (nd - 1, n))
    boot = r[pick, np.arange(1, nd)[:, None]].mean(-1)
    rank = lambda v: v[:, :, 0].argsort(1).argsort(1).astype(float)
    rho = corr_last(rank(W), rank(K))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return dict(point=float(r[:, 0].mean()), lo=float(lo), hi=float(hi),
                by_model=r[:, 0].tolist(), spearman=rho.tolist())


def r_difference(a, b, k, seed=SEED + 6):
    f = lambda v: corr_last(np.moveaxis(v, 1, -1), np.moveaxis(k, 1, -1))
    d = f(a) - f(b)
    n, nd = d.shape
    pick = np.random.default_rng(seed).integers(0, n, (nd - 1, n))
    lo, hi = np.nanpercentile(d[pick, np.arange(1, nd)[:, None]].mean(-1), [2.5, 97.5])
    return dict(point=float(d[:, 0].mean()), lo=float(lo), hi=float(hi))


def verdict(o, cross, n_models):
    if n_models < 6:
        return f"вердикту немає: {n_models} моделей із 6"
    if o["hi"] < 0.5:
        return "спростовано"
    if o["lo"] > 0.5 and sum(v > 0 for v in o["spearman"]) >= 5 and cross > 0.5:
        return "підтверджено"
    return "невизначено"


def main():
    C = bootstrap_C()
    models = []
    fam = {}
    engine = {q: {} for q in SCHEMES}
    cache = {}
    iso = {}
    gate_ok = {}
    for model in SIX:
        meta = json.loads(show(f"{kv_dir(model)}/meta.json"))
        gate_ok[model] = bool(meta.get("gates", {}).get("pass"))
        smeta = json.loads(show(f"{sim_dir(model)}/meta.json"))
        fam[model] = smeta["family"]
        if not gate_ok[model]:
            print(f"WARNING gate failed for {model}, excluded", file=sys.stderr)
            continue
        models.append(model)
        sim = load_sim(model)
        cache[model] = {}
        for x in LANGS:
            cache[model][x] = delta_cache(sim, x, C)[0]
        for q in SCHEMES:
            kv = load_engine(model, q)
            engine[q][model] = {x: engine_delta(kv, x, C) for x in LANGS}
        iso[model] = equal_noise(sim, load_iso(model), C)
    # Different windows: scalar engine delta on even/odd, cache delta on odd/even windows.
    even = np.zeros((1, 32)); even[0, ::2] = 1.0
    odd = 1.0 - even
    cross = {q: {} for q in SCHEMES}
    for q in SCHEMES:
        vals = []
        for model in models:
            sim = load_sim(model)
            kv = load_engine(model, q)
            row = {}
            for x in LANGS:
                ee = float(half_log((even @ kv[x]["kl"]) / (even @ kv[x]["n"]),
                                    (even @ kv["eng"]["kl"]) / (even @ kv["eng"]["n"]))[0])
                eo = float(half_log((odd @ kv[x]["kl"]) / (odd @ kv[x]["n"]),
                                    (odd @ kv["eng"]["kl"]) / (odd @ kv["eng"]["n"]))[0])
                ce = float(delta_cache(sim, x, even)[0][0])
                co = float(delta_cache(sim, x, odd)[0][0])
                row[x] = [ee, co, eo, ce]
            cross[q][model] = row
        h = np.array([[cross[q][m][x] for x in LANGS] for m in models])
        vals = float(np.mean([corr_last(h[:, :, i], h[:, :, i + 1]).mean() for i in (0, 2)]))
        cross[q] = vals

    T = lambda d: np.stack([[d[m][x] for x in LANGS] for m in models])
    K = T(cache)
    N = T(iso)
    out = dict(models=models, families=fam, gates_pass=gate_ok,
               seed_draws_window=SEED, seed_resample_family=SEED + 6, bootstrap=B,
               schemes={})
    for q in SCHEMES:
        M = T(engine[q])
        o = order(M, K)
        out["schemes"][q] = dict(
            order=o,
            r_different_windows=cross[q],
            verdict=verdict(o, cross[q], len(models)),
            against_equal_noise=dict(
                r_noise_cache=order(N, K),
                r_engine_minus_r_noise=r_difference(M, N, K),
                r_format_noise=order(M, N),
            ),
        )
    # Point values for descriptive audit.
    out["deltas_point"] = {
        q: {m: {x: float(engine[q][m][x][0]) for x in LANGS} for m in models} for q in SCHEMES
    }
    out["cache_point"] = {m: {x: float(cache[m][x][0]) for x in LANGS} for m in models}
    out["iso_point"] = {m: {x: float(iso[m][x][0]) for x in LANGS} for m in models}
    (HERE / "recount_da10.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for q in SCHEMES:
        s = out["schemes"][q]
        o = s["order"]
        print(f"=== {q} ===")
        print(f"r = {o['point']:.6f} [{o['lo']:.6f}, {o['hi']:.6f}]  by_model={[round(v,6) for v in o['by_model']]}")
        print(f"spearman={[round(v,6) for v in o['spearman']]}")
        print(f"r_different_windows={s['r_different_windows']:.6f} verdict={s['verdict']}")
        nq = s["against_equal_noise"]
        print("iso: r_noise_cache", nq["r_noise_cache"]["point"], [nq["r_noise_cache"]["lo"], nq["r_noise_cache"]["hi"]],
              "r_format_noise", nq["r_format_noise"]["point"], [nq["r_format_noise"]["lo"], nq["r_format_noise"]["hi"]],
              "r_engine_minus_r_noise", nq["r_engine_minus_r_noise"])


if __name__ == "__main__":
    main()
