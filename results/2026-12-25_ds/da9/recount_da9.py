#!/usr/bin/env python3
"""Independent D-A9 recount from raw llama.cpp Q4_K_M CSV and cache windows.csv @1c5df35b.

No imports of scripts/bits_gguf.py / bits_support.py / bits_analyze.py; own math and bootstrap.
Rule §14:
  r = Pearson correlation within each model between delta_GGUF (Q4_K_M: 1/2*log2[KL_lang/KL_eng])
      and delta_cache (L=16 crossing delta vs own English), 7 languages; mean over models;
      bootstrap 10 000 over families (here one model per family), then windows, seed order of D-A7
      (NTREX draw matrix is the second draw of default_rng(0) after a discard; model resample seed 6);
  refuted first if hi < 0.5; confirmed if lo > 0.5 and Spearman > 0 in >=5/6 models and
  r_different_windows > 0.5; else undetermined.
Reads only raw CSV/meta via git show 1c5df35b (branch claude/2026-12-22-bits); does not open gguf_second.json.
"""
from __future__ import annotations

import csv
import functools
import io
import json
import pathlib
import subprocess
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]
HERE = pathlib.Path(__file__).resolve().parent
REF = "1c5df35b"
SUPPORT = "results/2026-12-22_support"
BITS = "results/2026-12-22_bits"
MODELS = ("eurollm-1.7b", "gemma-3-4b-pt", "llama-3.2-3b", "olmo-2-1b", "qwen3-1.7b", "smollm3-3b")
PREC = {"olmo-2-1b": "fp32"}
LANGS = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell")
FORMATS = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K")
MAIN = "Q4_K_M"
GRID = (8, 11, 16, 23, 32, 64)
SUMS = ("n", "kl", "dh", "ek", "ev", "top1", "nfp", "nq")
B, SEED = 10000, 0


@functools.lru_cache(maxsize=None)
def show(path: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REF}:{path}"], text=True)


def make_draws(rng, b=B, nw=32):
    idx = rng.integers(0, nw, (b, nw))
    C = np.zeros((b + 1, nw), dtype=float)
    C[0] = 1.0
    np.add.at(C, (np.repeat(np.arange(1, b + 1), nw), idx.ravel()), 1.0)
    return C


def ci(x) -> dict:
    x = np.asarray(x, dtype=float)
    b = x[1:][np.isfinite(x[1:])]
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(point=float(x[0]), lo=float(lo), hi=float(hi))


def b_at(target: np.ndarray, bits: np.ndarray, logkl: np.ndarray) -> np.ndarray:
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


def read_windows(name: str) -> dict:
    path = f"{BITS}/data/{name}.{PREC.get(name, 'legacy32')}/windows.csv"
    raw = {}
    for r in csv.DictReader(io.StringIO(show(path))):
        if r.get("variant") != "a" or r.get("partner"):
            continue
        key = (r["corpus"], r["lang"], r["scheme"])
        d = raw.setdefault(key, {})
        w = int(r["window"])
        for c in SUMS:
            d.setdefault(c, {})[w] = float(r[c])
    out = {}
    for k, d in raw.items():
        out[k] = {c: np.array([v[w] for w in sorted(v)]) for c, v in d.items()}
    return out


def delta16(S: dict, corpus: str, lang: str, C: np.ndarray) -> np.ndarray:
    sf = lambda g, L: S[(corpus, g, f"u{L}")]
    lv = [L for L in GRID if (corpus, lang, f"u{L}") in S]
    en = (C @ sf("eng", 16)["kl"]) / (C @ sf("eng", 16)["n"])
    y = np.log(np.stack([(C @ sf(lang, L)["kl"]) / (C @ sf(lang, L)["n"]) for L in lv], -1))
    return np.clip(b_at(en, np.log2(lv), y) - 4.0, -1.0, 2.0)


def half_log(num, den):
    return np.clip(0.5 * np.log2(num / den), -1.0, 2.0)


def corr(a, b):
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def order(W, K, seed=SEED + 6):
    n, _, nd = W.shape
    r = corr(np.moveaxis(W, 1, -1), np.moveaxis(K, 1, -1))
    pick = np.random.default_rng(seed).integers(0, n, (nd - 1, n))
    boot = r[pick, np.arange(1, nd)[:, None]].mean(-1)
    rank = lambda v: v[:, :, 0].argsort(1).argsort(1).astype(float)
    rho = corr(rank(W), rank(K))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return dict(point=float(r[:, 0].mean()), lo=float(lo), hi=float(hi),
                by_model=r[:, 0].tolist(), spearman=rho.tolist())


def main() -> int:
    # D-A7 seeding: bits_gguf.windows() discards one NTREX draw matrix (flores), then returns the next
    rng = np.random.default_rng(SEED)
    make_draws(rng)
    C = make_draws(rng)
    even = np.zeros((1, C.shape[1]))
    even[0, ::2] = 1.0
    odd = 1.0 - even
    mean_w = lambda s, c: (c @ s[0]) / (c @ s[1])

    metas, G, cache = {}, {}, {}
    for n in MODELS:
        m = json.loads(show(f"{SUPPORT}/gguf/{n}.cuda/meta.json"))
        if not m.get("gates", {}).get("pass"):
            print("GATE FAILED", n, m.get("gates"))
            return 1
        metas[n] = m
        S = {}
        for x in ("eng", *LANGS):
            w = {}
            for r in csv.DictReader(io.StringIO(show(f"{SUPPORT}/gguf/{n}.cuda/ntrexgguf_{x}.csv"))):
                if r["scheme"] in FORMATS:
                    w.setdefault(r["scheme"], {})[int(r["window"])] = (float(r["kl_sum"]), int(r["n"]))
            S[x] = {q: np.array([w[q][i] for i in range(32)], dtype=float).T for q in FORMATS}
            assert all(v.shape == (2, 32) for v in S[x].values())
        G[n] = S
        cache[n] = read_windows(n)
    ms = sorted(MODELS)
    # D[format][model][lang] = half_log of Q4_K_M KL ratio with bootstrap
    D = {q: {} for q in FORMATS}
    delta_cache = {}
    cross = {}
    for n in ms:
        for q in FORMATS:
            D[q][n] = {}
        delta_cache[n], cross[n] = {}, {}
        for x in LANGS:
            for q in FORMATS:
                D[q][n][x] = half_log(mean_w(G[n][x][q], C), mean_w(G[n]["eng"][q], C))
            delta_cache[n][x] = delta16(cache[n], "ntrex", x, C)
            dg_even = lambda q, c: half_log(mean_w(G[n][x][q], c), mean_w(G[n]["eng"][q], c))
            cross[n][x] = [
                float(dg_even(MAIN, even)[0]),
                float(delta16(cache[n], "ntrex", x, odd)[0]),
                float(dg_even(MAIN, odd)[0]),
                float(delta16(cache[n], "ntrex", x, even)[0]),
            ]
    T = lambda d: np.stack([[d[n][x] for x in LANGS] for n in ms])
    M, K = T(D[MAIN]), T(delta_cache)
    o = order(M, K)
    h = np.array([[cross[n][x] for x in LANGS] for n in ms])
    cr = float(np.mean([corr(h[:, :, i], h[:, :, i + 1]).mean() for i in (0, 2)]))
    if o["hi"] < 0.5:
        verdict = "спростовано"
    elif o["lo"] > 0.5 and sum(v > 0 for v in o["spearman"]) >= 5 and cr > 0.5:
        verdict = "підтверджено"
    else:
        verdict = "невизначено"
    out = dict(
        source_ref=REF, models=ms, main=MAIN, bootstrap=dict(draws=B, seed=SEED, window_draw="second NTREX draw after one discard from default_rng(0)", model_seed=SEED + 6),
        gates={n: dict(pass_=metas[n]["gates"]["pass"], family=metas[n]["family"], gpu=metas[n].get("gpus"), device=metas[n].get("device")) for n in ms},
        r=o, r_by_model={n: o["by_model"][i] for i, n in enumerate(ms)},
        spearman={n: o["spearman"][i] for i, n in enumerate(ms)},
        r_different_windows=cr,
        verdict=verdict,
        deltas_gguf_q4={n: {x: ci(D[MAIN][n][x]) for x in LANGS} for n in ms},
        deltas_cache={n: {x: ci(delta_cache[n][x]) for x in LANGS} for n in ms},
    )
    print(f"r {o['point']:+.4f} [{o['lo']:+.4f}, {o['hi']:+.4f}]")
    print("r by model:", {n: round(o["by_model"][i], 4) for i, n in enumerate(ms)})
    print("spearman:", {n: round(o["spearman"][i], 4) for i, n in enumerate(ms)})
    print(f"r different windows: {cr:.4f}; verdict: {verdict}")
    (HERE / "recount_da9.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    lines = [
        "# D-A9 independent recount from raw llama.cpp Q4_K_M and cache windows.csv",
        "",
        f"Source: `origin/claude/2026-12-22-bits` @ `{REF}`; GGUF dirs `{SUPPORT}/gguf/<model>.cuda/`, "
        f"cache `{BITS}/data/<model>.<legacy32|fp32>/windows.csv` (rotation 0, as in D-A7). Own code; no imports of bits_*.py; "
        "gguf_second.json not opened before these numbers.",
        "Rule §14: r Pearson within model between delta_GGUF(Q4_K_M)=½·log2(KL_lang/KL_eng) and delta_cache(L=16 crossing delta vs own English), "
        "7 languages, mean over 6 models; paired window bootstrap 10 000 (D-A7 seed order: second NTREX draw of default_rng(0)), model resample seed 6.",
        "",
        "## Gates",
        "All six `meta.json` gates pass=true: " + ", ".join(f"{n} ({metas[n]['family']}, {metas[n].get('gpus')} {metas[n].get('device')})" for n in ms),
        "",
        "## Result",
        "",
        f"- **r = {o['point']:+.6f} [{o['lo']:+.6f}, {o['hi']:+.6f}]**",
        f"- **r different windows = {cr:.6f}**",
        f"- **Verdict: {verdict}**",
        "",
        "| Модель | r | Spearman |",
        "|---|---|---|",
    ]
    for i, n in enumerate(ms):
        lines.append(f"| {n} | {o['by_model'][i]:+.4f} | {o['spearman'][i]:+.4f} |")
    lines += ["", "## Per-language delta (points)", "",
              "| Модель | Мова | delta_GGUF Q4_K_M | delta_cache L=16 |", "|---|---|---|---|"]
    for n in ms:
        for x in LANGS:
            lines.append(f"| {n} | {x} | {out['deltas_gguf_q4'][n][x]['point']:+.4f} | {out['deltas_cache'][n][x]['point']:+.4f} |")
    (HERE / "RECOUNT_DA9.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", HERE / "RECOUNT_DA9.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
