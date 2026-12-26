#!/usr/bin/env python3
"""Independent recount of closed D-A7 (gguf.json / tab_text_cost r) and sibling pairs
(cache_siblings.json / weights_siblings*.json), from raw committed CSV only.

Reads via `git show origin/claude/2026-12-22-bits @ 6b384dbf` (and paper tab_text_cost for
the r-column comparison). Does NOT import bits_support.py or bits_analyze.py (own b_at, delta,
bootstrap, corr/order/levels, cluster_boot/regress/d6, equal_noise implementations).

Writes recount_result.json next to this script.
"""
from __future__ import annotations

import argparse
import csv
import functools
import io
import json
import math
import pathlib
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path(__file__).resolve().parents[3]
REF = "origin/claude/2026-12-22-bits"
CLOSED_SHA = "6b384dbf"
PAPER_REF = "origin/claude/2026-12-22-paper"
SUPPORT = "results/2026-12-22_support"
BITS = "results/2026-12-22_bits"
GRID = (8, 11, 16, 23, 32, 64)
LANGS = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell")
FORMATS = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K")
MAIN = "Q4_K_M"
SIX = ("falcon3-3b", "gemma-2-2b-it", "granite-3.3-2b", "phi-4-mini", "salamandra-2b", "tinyllama-1.1b")
PREC = {"tinyllama-1.1b": "fp32", "olmo-2-1b": "fp32"}
B, SEED = 10000, 0
SUMS = ("n", "kl", "dh", "ek", "ev", "top1", "nfp", "nq")
SEEN_FAMILY_OF = ("smollm3-3b", "llama-3.2-3b", "gemma-3-4b-pt", "qwen3-1.7b", "olmo-2-1b", "eurollm-1.7b")


@functools.lru_cache(maxsize=None)
def git_show(ref: str, path: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{ref}:{path}"], text=True)


def git_show_sha(rev: str, path: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{rev}:{path}"], text=True)


def make_draws(rng: np.random.Generator, b: int = B, nw: int = 32) -> np.ndarray:
    idx = rng.integers(0, nw, (b, nw))
    C = np.zeros((b + 1, nw))
    C[0] = 1.0
    np.add.at(C, (np.repeat(np.arange(1, b + 1), nw), idx.ravel()), 1.0)
    return C


def ci(x: np.ndarray) -> dict:
    x = np.asarray(x)
    b = x[1:][np.isfinite(x[1:])]
    lo, hi = np.percentile(b, [2.5, 97.5]) if len(b) else (np.nan, np.nan)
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


def read_windows(path: str) -> dict:
    """Return {(corpus, lang, scheme): {"n": arr, "kl": arr, "dh": arr, "nfp": arr}} for variant a, partner ''. """
    raw: dict = {}
    for r in csv.DictReader(io.StringIO(git_show(REF, path))):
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


def model_meta(name: str, base: str) -> dict:
    return json.loads(git_show(REF, f"{base}/{name}.{PREC.get(name, 'legacy32')}/meta.json"))


def delta16(S: dict, corpus: str, lang: str, C: np.ndarray, target_logv: str = "kl") -> np.ndarray:
    """delta16 with per_text=False (the cache surcharge; same formula as closed bits_support.delta16)."""
    Sf = lambda g, L: S[(corpus, g, f"u{L}")]
    lv = [L for L in GRID if (corpus, lang, f"u{L}") in S]
    en = (C @ Sf("eng", 16)["kl"]) / (C @ Sf("eng", 16)["n"])
    y = np.log(np.stack([(C @ Sf(lang, L)["kl"]) / (C @ Sf(lang, L)["n"]) for L in lv], -1))
    return np.clip(b_at(en, np.log2(lv), y) - 4.0, -1.0, 2.0)


def corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def order_recount(W: np.ndarray, K: np.ndarray, seed: int = SEED + 6) -> dict:
    n, _, nd = W.shape
    r = corr(np.moveaxis(W, 1, -1), np.moveaxis(K, 1, -1))
    pick = np.random.default_rng(seed).integers(0, n, (nd - 1, n))
    boot = r[pick, np.arange(1, nd)[:, None]].mean(-1)
    rank = lambda v: v[:, :, 0].argsort(1).argsort(1).astype(float)
    rho = corr(rank(W), rank(K))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return dict(point=float(r[:, 0].mean()), lo=float(lo), hi=float(hi),
                by_model=r[:, 0].tolist(), spearman=rho.tolist())


def levels_recount(P: dict, seed: int = SEED + 7) -> dict:
    n, _, nd = next(iter(P.values())).shape
    pick = np.random.default_rng(seed).integers(0, n, (nd - 1, n))
    out = {}
    for k, v in P.items():
        m = v.mean(1)
        lo, hi = np.nanpercentile(m[pick, np.arange(1, nd)[:, None]].mean(-1), [2.5, 97.5])
        out[k] = dict(point=float(m[:, 0].mean()), lo=float(lo), hi=float(hi), by_model=m[:, 0].tolist())
    return out


def cluster_boot(units: dict, fit, nb: int = 2000, seed: int = SEED + 4) -> np.ndarray:
    keys = sorted(units)
    rng = np.random.default_rng(seed)
    out = [fit([x for k in keys for x in units[k]], 0)]
    for b in range(nb):
        out.append(fit([x for i in rng.integers(0, len(keys), len(keys)) for x in units[keys[i]]], 1 + b))
    return np.array(out, float)


def regress(sel: list[str], w: int, D: dict, cols: list[dict], language: bool = False) -> np.ndarray:
    y = np.concatenate([[D[m][x][w] for x in LANGS] for m in sel])
    k = len(sel)
    X = [np.repeat(np.eye(k), 7, 0)]
    if language:
        X.append(np.tile(np.eye(7)[:, 1:], (k, 1)))
    X.append(np.concatenate([np.array([[c[m][x] for c in cols] for x in LANGS], float) for m in sel]))
    X = np.concatenate(X, 1)
    c, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    return c[-len(cols):] if rank == X.shape[1] else np.full(len(cols), np.nan)


def coef(D: dict, ms: list[str], fam: dict, cols: list[dict], names: list[str], language: bool = False) -> dict:
    units: dict = {}
    for m in ms:
        units.setdefault(fam[m], []).append(m)
    r = cluster_boot(units, lambda sel, w: regress(sel, w, D, cols, language))
    return dict({n: ci(r[:, i]) for i, n in enumerate(names)}, models=len(ms), families=len(units),
                undefined_draws=float(np.isnan(r[1:, 0]).mean()))


def d6(D: dict, nll: dict, tok: dict, fam: dict, adapted: set = frozenset(), seen=SEEN_FAMILY_OF) -> dict:
    old = {fam[m] for m in seen if m in fam}
    ms = [m for m in D if fam[m] not in old and m not in adapted and not m.startswith("qwen2.5")
          and all(x in D[m] for x in LANGS)]
    fams = sorted({fam[m] for m in ms})
    f = lambda sel, language=False: coef(D, sel, fam, [nll, tok], ["nll", "tokens"], language)
    r = dict(f(ms), by_model={m: regress([m], 0, D, [nll])[0] for m in ms},
             without_family={g: float(regress([m for m in ms if fam[m] != g], 0, D, [nll, tok])[0]) for g in fams})
    c = r["nll"]
    v = "підтверджено" if c["lo"] > 0 and min(r["without_family"].values()) > 0 else (
        "спростовано" if c["hi"] * math.log(2) < 0.05 else "невизначено")
    if len(fams) >= 3:
        r["with_language"] = f(ms, True)
        if v == "підтверджено" and not r["with_language"]["nll"]["lo"] > 0:
            v += " (не відокремлено від самої мови)"
    r["verdict"] = v if len(fams) >= 4 else f"проміжний ({len(fams)} родин): {v}"
    return r


# ---------------------------------------------------------------- D-A7 / gguf.json

def gguf_recount() -> dict:
    # bits_gguf.windows(): rng = default_rng(0); first draws discarded; second draws returned
    rng = np.random.default_rng(SEED)
    make_draws(rng)
    C = make_draws(rng)

    chars = json.loads(git_show(REF, f"{SUPPORT}/ids_meta.json"))["chars"]["ntrex"]
    # cache models S for six
    models = {}
    for n in SIX:
        w = read_windows(f"{SUPPORT}/data/{n}.{PREC.get(n, 'legacy32')}/windows.csv")
        models[n] = w
    # gguf data
    G = {}
    meta = {}
    for n in SIX:
        m = json.loads(git_show(REF, f"{SUPPORT}/gguf/{n}.cuda/meta.json"))
        assert m["gates"]["pass"], (n, m["gates"])
        meta[n] = m
        S = {}
        for x in ("eng", *LANGS):
            w = {}
            for r in csv.DictReader(io.StringIO(git_show(REF, f"{SUPPORT}/gguf/{n}.cuda/ntrexgguf_{x}.csv"))):
                if r["scheme"] not in FORMATS:
                    continue
                w.setdefault(r["scheme"], {})[int(r["window"])] = (float(r["kl_sum"]), int(r["n"]))
            S[x] = {k: np.array([v[i] for i in range(32)]).T for k, v in w.items()}
            assert all(v.shape[1] == 32 for v in S[x].values()), (n, x)
        G[n] = S

    ms = sorted(G)
    fam = {n: json.loads(git_show(REF, f"{SUPPORT}/data/{n}.{PREC.get(n, 'legacy32')}/meta.json"))["family"] for n in ms}
    half_log = lambda num, den: np.clip(0.5 * np.log2(num / den), -1, 2)
    mean = lambda s, c: (c @ s[0]) / (c @ s[1])
    D = {q: {n: {} for n in ms} for q in FORMATS}
    cache = {n: {} for n in ms}
    cache_half = {n: {} for n in ms}
    cross = {n: {} for n in ms}
    bpw_delta = {n: {} for n in ms}
    nll = {n: {} for n in ms}
    tok = {n: {} for n in ms}
    even = np.zeros((1, C.shape[1]))
    even[0, ::2] = 1
    bits = np.array([meta[ms[0]]["formats"][q]["bits_per_weight"] for q in FORMATS])[::-1]
    for n in ms:
        e = models[n][("ntrex", "eng", "u16")]
        for x in LANGS:
            s = models[n][("ntrex", x, "u16")]
            for q in FORMATS:
                D[q][n][x] = half_log(mean(G[n][x][q], C), mean(G[n]["eng"][q], C))
            cache[n][x] = delta16(models[n], "ntrex", x, C)
            cache_half[n][x] = half_log((C @ s["kl"]) / (C @ s["n"]), (C @ e["kl"]) / (C @ e["n"]))
            cross[n][x] = [float(v[0]) for v in (
                half_log(mean(G[n][x][MAIN], even), mean(G[n]["eng"][MAIN], even)),
                delta16(models[n], "ntrex", x, 1 - even),
                half_log(mean(G[n][x][MAIN], 1 - even), mean(G[n]["eng"][MAIN], 1 - even)),
                delta16(models[n], "ntrex", x, even),
            )]
            curve = np.log(np.stack([mean(G[n][x][q], C) for q in FORMATS[::-1]], -1))
            bpw_bits = np.array([meta[n]["formats"][q]["bits_per_weight"] for q in FORMATS])[::-1]
            bpw_delta[n][x] = np.clip(b_at(mean(G[n]["eng"][MAIN], C), bpw_bits, curve) - meta[n]["formats"][MAIN]["bits_per_weight"], -1, 2)
            lc = lambda k: math.log(s[k].sum() / sum(chars[x])) - math.log(e[k].sum() / sum(chars["eng"]))
            nll[n][x], tok[n][x] = lc("nfp"), lc("n")
    T = lambda d: np.stack([[d[m][x] for x in LANGS] for m in ms])
    K, M = T(cache), T(D[MAIN])
    o = order_recount(M, K)
    h = np.array([[cross[m][x] for x in LANGS] for m in ms])
    cr = float(np.mean([corr(h[:, :, i], h[:, :, i + 1]).mean() for i in (0, 2)]))
    res = lambda v: v - v.mean(1, keepdims=True) - v.mean(0, keepdims=True) + v.mean()
    slope = d6(D[MAIN], nll, tok, fam, set(), SEEN_FAMILY_OF)

    def verdict_gguf(o, slope, cross):
        if o["hi"] < 0.5 or slope["nll"]["hi"] * math.log(2) < 0.05:
            return "спростовано"
        ok = (o["lo"] > 0.5 and sum(v > 0 for v in o["spearman"]) >= 5 and slope["nll"]["lo"] > 0
              and min(slope["without_family"].values()) > 0 and cross > 0.5)
        return "підтверджено" if ok else "невизначено"

    V = dict(
        models=ms, main=MAIN,
        tied={m: meta[m]["formats"][MAIN]["tied"] for m in ms},
        order=o,
        r_different_windows=cr,
        slope=slope,
        verdict=verdict_gguf(o, slope, cr),
        r_without_language_means=float(corr(res(M[:, :, 0]).ravel(), res(K[:, :, 0]).ravel())),
        by_format={q: dict(order=order_recount(T(D[q]), K), level=levels_recount({"f": T(D[q])})["f"]) for q in FORMATS},
        r_without_language={m: {x: float(corr(np.delete(M[i, :, 0], j), np.delete(K[i, :, 0], j))) for j, x in enumerate(LANGS)} for i, m in enumerate(ms)},
        bits_per_weight=dict(order=order_recount(T(bpw_delta), K), level=levels_recount({"f": T(bpw_delta)})["f"]),
        levels=levels_recount({"format": M, "cache_half_log": T(cache_half)}),
        device="cuda",
    )

    # equal noise (against_equal_noise)
    def equal_noise(iso_dir: str, m: str) -> dict:
        S = {}
        for x in ("eng", *LANGS):
            w = {}
            for r in csv.DictReader(io.StringIO(git_show(REF, f"{iso_dir}/ntrexiso_{x}.csv"))):
                w.setdefault(float(r["scheme"][3:]), []).append((float(r["kl_sum"]), int(r["n"])))
            S[x] = {k: np.array(v, float).T for k, v in w.items()}
        eps = sorted(S["eng"])
        bbits = np.array([-0.5 * np.log2(k) for k in eps[::-1]])
        curve = lambda x: np.log(np.stack([(C @ S[x][k][0]) / (C @ S[x][k][1]) for k in eps[::-1]], -1))
        s = models[m][("ntrex", "eng", "u16")]
        at = -0.5 * np.log2((C @ s["dh"]) / (C @ s["n"]))
        ye = curve("eng")
        j = np.clip(np.searchsorted(bbits, at) - 1, 0, len(bbits) - 2)
        w0 = (at - bbits[j]) / (bbits[j + 1] - bbits[j])
        rr = np.arange(len(C))
        ref = np.exp(ye[rr, j] * (1 - w0) + ye[rr, j + 1] * w0)
        return {x: np.clip(b_at(ref, bbits, curve(x)) - at, -1, 2) for x in LANGS}

    noise = {}
    for n in ms:
        iso_dir = f"{SUPPORT}/iso/{n}.{PREC.get(n, 'legacy32')}"
        noise[n] = equal_noise(iso_dir, n)
    N = T(noise)

    def r_difference(a, b, k, seed=SEED + 6):
        f = lambda v: corr(np.moveaxis(v, 1, -1), np.moveaxis(k, 1, -1))
        d = f(a) - f(b)
        n_, nd = d.shape
        pick = np.random.default_rng(seed).integers(0, n_, (nd - 1, n_))
        lo, hi = np.nanpercentile(d[pick, np.arange(1, nd)[:, None]].mean(-1), [2.5, 97.5])
        return dict(point=float(d[:, 0].mean()), lo=float(lo), hi=float(hi))

    V["against_equal_noise"] = dict(
        r_noise_cache=order_recount(N, K),
        r_format_minus_r_noise=r_difference(M, N, K),
        r_format_noise=order_recount(M, N),
    )

    # compare tab_text_cost r-column (models + mean; limits are paper's own seed)
    tex = git_show(PAPER_REF, "paper/latex/generated/tab_text_cost.tex")
    table_r = {}
    names = {"Falcon3-3B": "falcon3-3b", "Gemma-2-2B-IT": "gemma-2-2b-it", "Granite-3.3-2B": "granite-3.3-2b",
             "Phi-4-mini": "phi-4-mini", "Salamandra-2B": "salamandra-2b", "TinyLlama-1.1B": "tinyllama-1.1b"}
    for line in tex.splitlines():
        parts = [p.strip() for p in line.rstrip("\\ ").split("&")]
        if len(parts) >= 6 and parts[0] in names:
            table_r[names[parts[0]]] = (parts[5], round(o["by_model"][ms.index(names[parts[0]])], 2))
        if line.startswith("All six"):
            table_r["all_six"] = (parts[5], round(o["point"], 2))
    return dict(value=V, tab_text_cost_r=table_r)


# ---------------------------------------------------------------- siblings

def cache_siblings_recount() -> dict:
    rng = np.random.default_rng(SEED)
    _Cflores = make_draws(rng)
    Cn = make_draws(rng)
    Cw = make_draws(rng)
    pairs = {
        "4b": ("mamaylm-4b", "bggpt-4b", "ukr", "bul", f"{SUPPORT}/data"),
        "9b": ("mamaylm-9b", "bggpt-9b", "ukr", "bul", f"{BITS}/data"),
        "7b": ("bielik-7b", "leolm-7b", "pol", "deu", f"{SUPPORT}/data"),
    }
    out = {}
    for size, (m, b, one, two, base) in pairs.items():
        for corpus, C in (("ntrex", Cn), ("wmt24pp", Cw)):
            D = {}
            for n in (m, b):
                w = read_windows(f"{base}/{n}.legacy32/windows.csv")
                D[n] = {x: delta16(w, corpus, x, C) for x in (*LANGS,)}
                # require eng + all seven present; assert monotonic already in delta16? add gate
            u = D[b][one] - D[m][one]
            v = D[m][two] - D[b][two]
            mean = (u + v) / 2.0
            q = {one: ci(u), two: ci(v), "mean": ci(mean)}
            verdict = ("не повторено" if q["mean"]["hi"] < 0.12
                       else "повторено" if min(q[one]["lo"], q[two]["lo"]) > 0 else "невизначено")
            out[f"{size} {corpus}"] = dict(verdict=verdict, **q)
    return out


def siblings_verdict(q: dict, x: str, y: str) -> str:
    return "не повторено" if q["mean"]["hi"] < 0.12 else (
        "повторено" if min(q[x]["lo"], q[y]["lo"]) > 0 else "невизначено")


def weights_siblings_recount() -> tuple[dict, dict]:
    rng = np.random.default_rng(SEED)
    make_draws(rng)
    C = make_draws(rng)
    pairs = {
        "4b": ("mamaylm-4b", "bggpt-4b", "ukr", "bul"),
        "9b": ("mamaylm-9b", "bggpt-9b", "ukr", "bul"),
        "7b": ("bielik-7b", "leolm-7b", "pol", "deu"),
    }
    outs, extras = {}, {}
    for size, (m, b, one, two) in pairs.items():
        root = f"{SUPPORT}/wq_siblings"
        langs = [x for x in LANGS if x in (one, two) or all(
            _file_exists(f"{root}/{n}.legacy32/ntrexwq_{x}.csv") for n in (m, b))]
        D = {}
        for n in (m, b):
            S = {}
            for x in ("eng", *langs):
                w = {}
                for r in csv.DictReader(io.StringIO(git_show(REF, f"{root}/{n}.legacy32/ntrexwq_{x}.csv"))):
                    w.setdefault(int(r["scheme"][1:]), []).append((float(r["kl_sum"]), int(r["n"])))
                v = {L: np.array(w[L], float).T for L in GRID}
                assert all(v[L].shape[1] == 32 for L in GRID), (n, x)
                S[x] = np.stack([(C @ v[L][0]) / (C @ v[L][1]) for L in GRID], -1)
                assert all(np.diff(S[x][0]) < 0), (n, x, S[x][0])
            D[n] = {x: np.clip(b_at(S["eng"][:, 2], np.log2(GRID), np.log(S[x])) - 4, -1, 2) for x in langs}
        u = D[b][one] - D[m][one]
        v = D[m][two] - D[b][two]
        mean = (u + v) / 2.0
        q = {one: ci(u), two: ci(v), "mean": ci(mean)}
        outs[size] = dict(verdict=siblings_verdict(q, one, two), **q,
                         deltas={n: {x: ci(d) for x, d in e.items()} for n, e in D.items()})
        extras[size] = sorted(set(langs) - {one, two})
    return ({"4b": outs["4b"], "9b": outs["9b"], "7b": outs["7b"]}, extras)


@functools.lru_cache(maxsize=None)
def _file_exists(path: str) -> bool:
    try:
        subprocess.check_output(["git", "-C", str(ROOT), "cat-file", "-e", f"{REF}:{path}"], stderr=subprocess.DEVNULL)
        return True
    except subprocess.CalledProcessError:
        return False


def compare(a, b, path="") -> list[dict]:
    diffs = []

    def walk(x, y, p):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                if k not in x:
                    diffs.append(dict(path=f"{p}.{k}", note="only in ref", ref=y[k]))
                elif k not in y:
                    diffs.append(dict(path=f"{p}.{k}", note="only in ours", ours=x[k]))
                else:
                    walk(x[k], y[k], f"{p}.{k}")
        elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
            d = abs(float(x) - float(y))
            if d > 1e-12:
                diffs.append(dict(path=p, ours=x, ref=y, abs_diff=d))
        elif x != y:
            diffs.append(dict(path=p, ours=x, ref=y))

    walk(a, b, path)
    return diffs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(HERE / "recount_result.json"))
    a = ap.parse_args()
    gg = gguf_recount()
    cs = cache_siblings_recount()
    ws, extras = weights_siblings_recount()
    ref_gg = json.loads(git_show(REF, f"{SUPPORT}/gguf.json"))
    ref_cs = json.loads(git_show(REF, f"{SUPPORT}/cache_siblings.json"))
    ref_ws = json.loads(git_show(REF, f"{SUPPORT}/weights_siblings.json"))
    ref_w9 = json.loads(git_show(REF, f"{SUPPORT}/weights_siblings_9b.json"))
    ref_w7 = json.loads(git_show(REF, f"{SUPPORT}/weights_siblings_7b.json"))
    diffs_gg = compare(gg["value"], ref_gg, "gguf")
    diffs_cs = compare(cs, ref_cs, "cache_siblings")
    diffs_ws = compare(ws["4b"], ref_ws, "weights_siblings")
    diffs_w9 = compare(ws["9b"], ref_w9, "weights_siblings_9b")
    # 7b: close JSON has only deu/pol/ukr deltas (ces/tur files were added later); compare common fields + note extras
    # closed 7b JSON was written before ces/tur files existed; compare all common keys and record extras separately
    ws7_common = dict(ws["7b"])
    ws7_common["deltas"] = {n: {x: v for x, v in e.items() if x in ref_w7["deltas"][n]} for n, e in ws["7b"]["deltas"].items()}
    diffs_w7 = compare(ws7_common, ref_w7, "weights_siblings_7b")
    # table r comparison
    table_mismatch = {k: v for k, v in gg["tab_text_cost_r"].items() if abs(float(v[0]) - float(v[1])) > 0.005 + 1e-9}
    payload = dict(
        source_ref=REF, closed_commit=CLOSED_SHA,
        note="Independent recount from raw committed CSV; no import of bits_support/bits_analyze.",
        gguf=gg["value"], cache_siblings=cs, weights_siblings=ws,
        weights_siblings_extra_languages_at_6b=extras,
        tab_text_cost_r=gg["tab_text_cost_r"],
        comparison=dict(
            gguf_diffs=diffs_gg, cache_siblings_diffs=diffs_cs,
            weights_siblings_diffs=diffs_ws, weights_siblings_9b_diffs=diffs_w9,
            weights_siblings_7b_diffs=diffs_w7,
            tab_text_cost_r_mismatches=table_mismatch,
        ),
    )
    pathlib.Path(a.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", a.out)
    print("gguf diffs >1e-12:", len(diffs_gg), "| cache_siblings:", len(diffs_cs),
          "| weights_siblings:", len(diffs_ws), "w9:", len(diffs_w9), "w7:", len(diffs_w7),
          "| table r mismatch:", len(table_mismatch))
    for name, ds in (("gguf", diffs_gg), ("cache", diffs_cs), ("w4", diffs_ws), ("w9", diffs_w9), ("w7", diffs_w7)):
        for d in ds[:10]:
            print(" ", name, d)
    for d in table_mismatch.items():
        print("  table_r", d)
    print("extra langs at 6b (not in closed 7b JSON deltas):", extras)
    # main headline numbers
    print("gguf order:", gg["value"]["order"]["point"], gg["value"]["order"]["lo"], gg["value"]["order"]["hi"],
          "spearman>0:", sum(v > 0 for v in gg["value"]["order"]["spearman"]), "verdict:", gg["value"]["verdict"])
    for q in FORMATS:
        o = gg["value"]["by_format"][q]["order"]
        print(f"  {q}: r={o['point']:.6f} [{o['lo']:.6f}, {o['hi']:.6f}]")
    print("slope nll:", gg["value"]["slope"]["nll"])
    print("cache_siblings keys:", list(cs))
    for k, v in cs.items():
        print(" ", k, v["verdict"], "mean", round(v["mean"]["point"], 6), [round(v["mean"]["lo"], 6), round(v["mean"]["hi"], 6)])
    for k, v in ws.items():
        print(" weights", k, v["verdict"], "mean", round(v["mean"]["point"], 6),
              [round(v["mean"]["lo"], 6), round(v["mean"]["hi"], 6)])
    return 1 if (diffs_gg or diffs_cs or diffs_ws or diffs_w9 or diffs_w7 or table_mismatch) else 0


if __name__ == "__main__":
    sys.exit(main())
