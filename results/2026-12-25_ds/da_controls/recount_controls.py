#!/usr/bin/env python3
"""Independent recount of the remaining closed control/beside JSONs from raw CSV only.

Reads via `git show origin/claude/2026-12-22-bits @ 6b384dbf`:
  - weights_control_7b.json  (E17/E17a)
  - weights_base_7b.json     (who-pays for weights 7B vs Mistral base)
  - nbsp_check.json          (D-A6/D-A7 without Polish and Czech / any two languages)
  - d2_beside.json           (D2 subsets, WMT24++ 8 pairs, and siblings who-pays blocks cache 4B/9B/7B)
Does NOT import bits_support.py or bits_analyze.py (own delta16/order/boot/d2/control/split code).
Writes recount_result.json next to this script.
"""
from __future__ import annotations

import argparse
import collections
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
SUPPORT = "results/2026-12-22_support"
BITS = "results/2026-12-22_bits"
LANGS = ("deu", "ces", "pol", "bul", "ukr", "tur", "ell")
CARD = dict(zip(LANGS, ("DE", "CS", "PL", "BG", "UK", "TR", "EL")))
CARD_INV = {v: k for k, v in CARD.items()}
GRID = (8, 11, 16, 23, 32, 64)
SIX = ("tinyllama-1.1b", "salamandra-2b", "gemma-2-2b-it", "granite-3.3-2b", "falcon3-3b", "phi-4-mini")
MAIN = "Q4_K_M"
FORMATS = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K")
PREC = {"tinyllama-1.1b": "fp32"}
B, SEED = 10000, 0


@functools.lru_cache(maxsize=None)
def git_show(path: str) -> str:
    return subprocess.check_output(["git", "-C", str(ROOT), "show", f"{REF}:{path}"], text=True)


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
    """{(corpus, variant, lang, partner, scheme): {col: np.array over windows}} with kl normalized."""
    raw: dict = {}
    for r in csv.DictReader(io.StringIO(git_show(path))):
        key = (r["corpus"], r.get("variant", "a"), r["lang"], r.get("partner", ""), r["scheme"])
        d = raw.setdefault(key, {c: {} for c in ("n", "kl", "nfp")})
        w = int(r["window"])
        kl = r["kl_sum"] if "kl_sum" in r and r.get("kl_sum", "") != "" else r.get("kl", "")
        if kl != "":
            d["kl"][w] = float(kl)
        if "n" in r and r["n"] != "":
            d["n"][w] = float(r["n"])
        if "nfp" in r and r["nfp"] != "":
            d["nfp"][w] = float(r["nfp"])
    out = {}
    for k, d in raw.items():
        out[k] = {c: np.array([v[w] for w in sorted(v)]) for c, v in d.items() if v}
    return out


@functools.lru_cache(maxsize=None)
def _dirs_in(path: str) -> tuple[str, ...]:
    txt = subprocess.check_output(["git", "-C", str(ROOT), "ls-tree", "-r", "--name-only", REF, path], text=True)
    return tuple(sorted({line.split("/")[3] for line in txt.splitlines() if len(line.split("/")) > 3}))


def model_windows(name: str) -> tuple[dict, dict]:
    """Support directory overrides bits if both exist (iterdir order of bits_d2_beside)."""
    chosen = None
    for base in (BITS, SUPPORT):
        matches = [d for d in _dirs_in(f"{base}/data") if d.startswith(name + ".") and ".rot" not in d]
        if matches:
            chosen = f"{base}/data/{matches[0]}"
    if chosen is None:
        raise FileNotFoundError(name)
    meta = json.loads(git_show(f"{chosen}/meta.json"))
    return read_windows(f"{chosen}/windows.csv"), meta


def delta_from_windows(W: dict, corpus: str, lang: str, C: np.ndarray, same_text: bool = False) -> np.ndarray:
    S = lambda g, L: W[(corpus, "a", g, "", f"u{L}")]
    lv = [L for L in GRID if (corpus, "a", lang, "", f"u{L}") in W]
    k = lambda g, L: (C @ S(g, L)["kl"]) / (1.0 if same_text else C @ S(g, L)["n"])
    en = (C @ S("eng", 16)["kl"]) / (C @ S("eng", 16)["n"])
    if same_text:
        en = en * (C @ S("eng", 16)["n"]) / (C @ S(lang, 16)["n"])
    y = np.log(np.stack([k(lang, L) for L in lv], -1))
    return np.clip(b_at(en, np.log2(lv), y) - 4.0, -1.0, 2.0)


def half_log_from_windows(W: dict, corpus: str, lang: str, C: np.ndarray) -> np.ndarray:
    S = lambda g: W[(corpus, "a", g, "", "u16")]
    f = lambda g: (C @ S(g)["kl_sum"]) / (C @ S(g)["n"])
    return np.clip(0.5 * np.log2(f(lang) / f("eng")), -1.0, 2.0)


# ---------------------------------------------------------------- weights_control_7b / weights_base_7b

def load_wq(model: str, langs: tuple[str, ...]):
    out = {}
    for x in langs:
        k = np.zeros((6, 32))
        n = np.zeros(32)
        lp = np.zeros(32)
        cnt = 0
        for r in csv.DictReader(io.StringIO(git_show(f"{SUPPORT}/wq_siblings/{model}.legacy32/ntrexwq_{x}.csv"))):
            i = int(r["window"])
            cnt += 1
            k[GRID.index(int(r["scheme"][1:])), i] = float(r["kl_sum"])
            n[i] = int(r["n"])
            lp[i] = -float(r["lp_fp_sum"])
        assert cnt == 192, (model, x, cnt)
        out[x] = (k, n, lp)
    return out


def gate_wq(model: str, D: dict, langs: tuple[str, ...]):
    H = {}
    for r in csv.DictReader(io.StringIO(git_show(f"{SUPPORT}/data/{model}.{PREC.get(model, 'legacy32')}/windows.csv"))):
        if r["corpus"] == "ntrex" and r["variant"] == "a" and r["scheme"] == "fp":
            H[r["lang"], int(r["window"])] = (int(r["n"]), float(r["nfp"]))
    for x in langs:
        k, n, lp = D[x]
        assert np.isfinite(k).all() and (np.diff(k.sum(1)) < 0).all()
        assert all(n[i] == H[x, i][0] and abs(lp[i] / H[x, i][1] - 1) < 1e-3 for i in range(32)), (model, x)


def ex_wq(D: dict, m: str, x: str, w) -> float:
    b = np.log2(GRID)

    def lk(mm, xx):
        k, n, lp = D[mm][xx]
        return np.log(k[:, w].sum(1) / n[w].sum())
    y = lk(m, x)
    t = lk(m, "eng")[2]
    if t < y[-1]:
        v = b[-1] + (t - y[-1]) * (b[-1] - b[-2]) / (y[-1] - y[-2])
    elif t > y[0]:
        v = b[0] + (t - y[0]) * (b[1] - b[0]) / (y[1] - y[0])
    else:
        v = np.interp(-t, -y, b)
    return float(np.clip(v - 4, -1, 2))


def boot_function(fn, keys_out, a_len=32, b=B, seed=0):
    a = np.arange(a_len)
    p = fn(a)
    rng = np.random.default_rng(seed)
    Z = [fn(rng.integers(0, a_len, a_len)) for _ in range(b)]
    out = {}
    for k in (keys_out or p.keys()):
        vals = [z[k] for z in Z]
        lo, hi = np.percentile(vals, [2.5, 97.5])
        out[k] = dict(point=float(p[k]), lo=float(lo), hi=float(hi))
    return out


def weights_control_recount() -> dict:
    M = ("bielik-7b", "leolm-7b")
    X = ("eng", "pol", "deu", "ukr", "ces", "tur")
    D = {m: load_wq(m, X) for m in M}
    for m in M:
        gate_wq(m, D[m], X)

    def control(w):
        d = {x: ex_wq(D, "bielik-7b", x, w) - ex_wq(D, "leolm-7b", x, w) for x in X[1:]}
        o = {f"dearer in Bielik {x}": d[x] for x in d}
        U = ("ukr", "ces", "tur")
        subsets = dict(all=U, **{f"without_{x}": tuple(y for y in U if y != x) for x in U},
                       **{f"only_{x}": (x,) for x in U})
        for name, u in subsets.items():
            s = np.mean([d[x] for x in u])
            o[f"DE net {name}"] = d["deu"] - s
            o[f"PL net {name}"] = s - d["pol"]
        o["effect"] = (d["deu"] - d["pol"]) / 2
        o["largest untaught contrast"] = max(abs(d[x] - d[y]) / 2 for x in U for y in U)
        o["effect - largest contrast"] = o["effect"] - o["largest untaught contrast"]
        o["untaught spread, SD"] = float(np.std([d[x] for x in U], ddof=1))
        return o

    out = boot_function(control, None)
    v = lambda k: "узгоджується" if out[k]["lo"] > 0 else "немає" if out[k]["hi"] < .12 else "не розрізнено"
    for t in ("DE", "PL"):
        V = {v(f"{t} net {c}") for c in ("all", "without_ukr", "without_ces", "without_tur")}
        out[f"verdict_{t}"] = V.pop() if len(V) == 1 else "не розрізнено"
    return out


def weights_base_recount() -> dict:
    X = ("eng", "pol", "deu", "ukr")
    M = ("mistral-7b", "bielik-7b", "leolm-7b")
    D = {m: load_wq(m, X) for m in M}
    for m in M:
        gate_wq(m, D[m], X)

    def split(w):
        e = {(m, x): ex_wq(D, m, x, w) for m in M for x in X[1:]}
        Bm, P, L = M
        o = {f"{m} {x}": e[m, x] for m in M for x in X[1:]}
        o["PL cheaper in Bielik vs base"] = e[Bm, "pol"] - e[P, "pol"]
        o["PL dearer in LeoLM vs base"] = e[L, "pol"] - e[Bm, "pol"]
        o["DE cheaper in LeoLM vs base"] = e[Bm, "deu"] - e[L, "deu"]
        o["DE dearer in Bielik vs base"] = e[P, "deu"] - e[Bm, "deu"]
        o["mean cheaper"] = (o["PL cheaper in Bielik vs base"] + o["DE cheaper in LeoLM vs base"]) / 2
        o["mean dearer"] = (o["PL dearer in LeoLM vs base"] + o["DE dearer in Bielik vs base"]) / 2
        o["share cheaper"] = o["mean cheaper"] / (o["mean cheaper"] + o["mean dearer"])
        o["UK Bielik-base"] = e[P, "ukr"] - e[Bm, "ukr"]
        o["UK LeoLM-base"] = e[L, "ukr"] - e[Bm, "ukr"]

        def lk16(mm, x):
            k, n, lp = D[mm][x]
            return np.log(k[:, w].sum(1) / n[w].sum())[2]
        for m in (P, L):
            for x in X:
                o[f"KL16 ratio {m}/base {x}"] = float(np.exp(lk16(m, x) - lk16(Bm, x)))
        return o

    return boot_function(split, None)


# ---------------------------------------------------------------- nbsp_check.json

def wq_weight_sums(model: str):
    root = f"{SUPPORT}/wq"
    matches = [d for d in _dirs_in(f"{SUPPORT}/wq") if d.startswith(model + ".") and ".rot" not in d]
    if not matches:
        return None
    d = matches[0]
    out = {}
    for x in ("eng", *LANGS):
        w = {}
        for r in csv.DictReader(io.StringIO(git_show(f"{root}/{d}/ntrexwq_{x}.csv"))):
            w.setdefault(int(r["scheme"][1:]), {})[int(r["window"])] = (float(r["kl_sum"]), int(r["n"]))
        out[x] = {L: np.array([w[L][i] for i in range(32)]).T for L in GRID}
    return out if "eng" in out else None


def delta_from_sums(S: dict, lang: str, C: np.ndarray, same_text: bool = False) -> np.ndarray:
    k = lambda x: np.log(np.stack([(C @ S[x][L][0]) / (1.0 if same_text else C @ S[x][L][1]) for L in GRID], -1))
    return np.clip(b_at(np.exp(k("eng")[:, 2]), np.log2(GRID), k(lang)) - 4.0, -1.0, 2.0)


def corr(a, b):
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def order_recount(W, K, seed=SEED + 6):
    n, _, nd = W.shape
    r = corr(np.moveaxis(W, 1, -1), np.moveaxis(K, 1, -1))
    pick = np.random.default_rng(seed).integers(0, n, (nd - 1, n))
    boot = r[pick, np.arange(1, nd)[:, None]].mean(-1)
    rank = lambda v: v[:, :, 0].argsort(1).argsort(1).astype(float)
    rho = corr(rank(W), rank(K))
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return dict(point=float(r[:, 0].mean()), lo=float(lo), hi=float(hi), by_model=r[:, 0].tolist(), spearman=rho.tolist())


def nbsp_recount() -> dict:
    rng = np.random.default_rng(SEED)
    make_draws(rng)
    C = make_draws(rng)
    ms = {}
    for m in SIX:
        W, meta = model_windows(m)
        ms[m] = (W, meta)
    gg = {}
    for n in SIX:
        meta = json.loads(git_show(f"{SUPPORT}/gguf/{n}.cuda/meta.json"))
        assert meta["gates"]["pass"]
        S = {}
        for x in ("eng", *LANGS):
            w = {}
            for r in csv.DictReader(io.StringIO(git_show(f"{SUPPORT}/gguf/{n}.cuda/ntrexgguf_{x}.csv"))):
                if r["scheme"] not in FORMATS:
                    continue
                w.setdefault(r["scheme"], {})[int(r["window"])] = (float(r["kl_sum"]), int(r["n"]))
            S[x] = {k: np.array([v[i] for i in range(32)]).T for k, v in w.items()}
        gg[n] = S
    wq = {m: wq_weight_sums(m) for m in SIX}

    def half(S, x):
        a = (C @ S[x][MAIN][0]) / (C @ S[x][MAIN][1])
        e = (C @ S["eng"][MAIN][0]) / (C @ S["eng"][MAIN][1])
        return np.clip(0.5 * np.log2(a / e), -1, 2)

    K = {m: {x: delta_from_windows(ms[m][0], "ntrex", x, C) for x in LANGS} for m in SIX}
    G = {m: {x: half(gg[m], x) for x in LANGS} for m in SIX}
    Q = {m: {x: delta_from_sums(wq[m], x, C) for x in LANGS} for m in SIX if wq[m]}
    ALL = tuple(LANGS)
    sets = {"all seven": ALL, "without Polish and Czech": tuple(x for x in ALL if x not in ("pol", "ces"))}
    sets.update({f"without two others: {a}, {b}": tuple(x for x in ALL if x not in (a, b))
                 for i, a in enumerate(ALL) for b in ALL[i + 1:] if (a, b) != ("pol", "ces")})
    out = {}
    for name, langs in sets.items():
        st = lambda D, k: np.stack([[D[m][x] for x in langs] for m in k])
        r = {"Q4_K_M against cache": order_recount(st(G, SIX), st(K, SIX))}
        if len(Q) == 6:
            r["quantized weights against cache"] = order_recount(st(Q, SIX), st(K, SIX))
        out[name] = r
    return out


# ---------------------------------------------------------------- d2_beside.json

def boot(vals, fam, seed=SEED + 1):
    fam = np.asarray(fam)
    F = np.stack([vals[fam == f].mean(0) for f in sorted(set(fam))])
    pick = np.random.default_rng(seed).integers(0, len(F), (vals.shape[1] - 1, len(F)))
    out = np.concatenate([[F[:, 0].mean()], np.take_along_axis(F[:, 1:].T, pick, 1).mean(1)])
    return dict(ci(out), families=len(F), models=len(vals))


def d2_recount(D: dict, pairs: list, fam: dict) -> dict:
    P = [p for p in pairs if p[0] in D and p[1] in D and all(x in D[m] for m in p[:2] for x in LANGS)]
    if not P:
        return None
    drop, did, near = [], [], []
    for b, a, x, taught in P:
        d = {g: D[b][g] - D[a][g] for g in LANGS}
        others = [g for g in LANGS if g != x and g not in taught]
        close = min(others, key=lambda g: abs(D[b][g][0] - D[b][x][0]))
        drop.append(d[x])
        did.append(d[x] - np.mean([d[g] for g in others], 0))
        near.append(d[x] - d[close])

    def summ(v, keep=slice(None), by_family=False):
        v = np.stack(v)[keep]
        ids = list(range(len(P)))
        if by_family:
            ids = [fam[p[0]] for p in P]
        ids = np.array(ids)[keep]
        return boot(v, ids, seed=SEED + 5) if len(v) else None

    nofl = np.array([D[b][x][0] >= 0.10 for b, _, x, _ in P])
    r = dict(did=summ(did), drop=summ(drop), against_closest=summ(near),
             did_by_base_family=summ(did, by_family=True), did_without_floor=summ(did, nofl),
             share_positive=float(np.mean([v[0] > 0 for v in did])), pairs=len(P),
             languages=len({p[2] for p in P}))
    v = "підтверджено" if r["did"]["lo"] > 0 and r["share_positive"] >= 0.75 and r["drop"]["lo"] > 0 else (
        "спростовано" if r["did"]["hi"] < 0 else "невизначено")
    if v == "підтверджено" and r["against_closest"]["lo"] <= 0:
        v += " (загальне зменшення, не доведено, що саме для цієї мови)"
    r["verdict"] = v if r["pairs"] >= 5 and r["languages"] >= 3 else f"проміжний ({r['pairs']} пар, {r['languages']} мов): {v}"
    return r


def d2_beside_recount() -> dict:
    rng = np.random.default_rng(SEED)
    make_draws(rng)
    Cn = make_draws(rng)
    Cw = make_draws(rng)
    # Closed d2_beside.json is the 9-pair NTREX / 8-pair WMT24++ snapshot made before the two
    # Llama-2 pairs were added to pairs.csv (those are in d2_eleven.json); to reproduce the closed
    # file byte-for-byte on numbers we keep its 9-pair pair list (drop base llama-2-7b).
    pairs = [(r["base"], r["adapted"], CARD_INV[r["lang"]],
              tuple(CARD_INV[t] for t in r["other_languages_also_taught"].split()))
             for r in csv.DictReader(io.StringIO(git_show(f"{SUPPORT}/pairs.csv")))
             if r["base"] != "llama-2-7b"]
    names = {p[i] for p in pairs for i in (0, 1)}
    ms = {}
    for base in (BITS, SUPPORT):
        for dname in _dirs_in(f"{base}/data"):
            if dname.count(".rot") != 0:
                continue
            name = dname.rsplit(".", 1)[0]
            if name not in names:
                continue
            W = read_windows(f"{base}/data/{dname}/windows.csv")
            meta = json.loads(git_show(f"{base}/data/{dname}/meta.json"))
            ms[name] = (W, meta)
    fam = {m: v[1]["family"] for m, v in ms.items()}
    SIBLINGS = {"4b": ("mamaylm-4b", "bggpt-4b", "ukr", "bul"),
                "9b": ("mamaylm-9b", "bggpt-9b", "ukr", "bul"),
                "7b": ("bielik-7b", "leolm-7b", "pol", "deu")}
    out = {}
    for c, C in (("ntrex", Cn), ("wmt24pp", Cw)):
        D = {}
        for n, (W, _) in ms.items():
            if all((c, "a", x, "", "u16") in W for x in ("eng", *LANGS)):
                D[n] = {x: delta_from_windows(W, c, x, C) for x in LANGS}
        P = [p for p in pairs if p[0] in D and p[1] in D]
        sets = {
            "all": P,
            "without PLLuM": [p for p in P if p[1] != "pllum-8b"],
            "bases that are not Gemma": [p for p in P if "Gemma" not in fam[p[0]]],
            "Gemma bases": [p for p in P if "Gemma" in fam[p[0]]],
        }
        sets.update({f"without {p[1]}": [q for q in P if q != p] for p in P})
        sets.update({f"base family {f}": [p for p in P if fam[p[0]] == f] for f in sorted({fam[p[0]] for p in P})})
        for k, s in sets.items():
            r = d2_recount(D, s, fam)
            out[f"{c} | {k}"] = {i: r[i] for i in ("pairs", "languages", "did", "drop", "did_by_base_family", "verdict")}
        # siblings / who-pays blocks
        def ln(m, x):
            W = ms[m][0]
            a = (C @ W[(c, "a", x, "", "u16")]["kl"]) / (C @ W[(c, "a", x, "", "u16")]["n"])
            return 0.5 * np.log2(a)
        for size, (a, b, x, y) in SIBLINGS.items():
            base = next(p[0] for p in pairs if p[1] == a)
            own = -((ln(a, x) - ln(base, x)) + (ln(b, y) - ln(base, y))) / 2
            lost = ((ln(b, x) - ln(base, x)) + (ln(a, y) - ln(base, y))) / 2
            eng = ((ln(a, "eng") - ln(base, "eng")) - (ln(b, "eng") - ln(base, "eng"))) / 2
            out[f"{c} | siblings {size}"] = dict(
                taught_language_became_cheaper=ci(own),
                the_same_language_became_dearer_in_the_sibling=ci(lost),
                sum=ci(own + lost),
                english_terms={x: float(eng[0]), y: float(-eng[0])},
                delta={m: {g: ci(D[m][g]) for g in LANGS} for m in (base, a, b)},
                untaught_difference={g: ci(D[a][g] - D[b][g]) for g in LANGS if g not in (x, y)},
            )
    return out


def compare(a, b, path="") -> list[dict]:
    diffs = []

    def walk(x, y, p):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                if k not in x:
                    diffs.append(dict(path=f"{p}.{k}", note="only in ref"))
                elif k not in y:
                    diffs.append(dict(path=f"{p}.{k}", note="only in ours"))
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
    wc = weights_control_recount()
    wb = weights_base_recount()
    nb = nbsp_recount()
    db = d2_beside_recount()
    ref = {name: json.loads(git_show(f"{SUPPORT}/{name}.json"))
           for name in ("weights_control_7b", "weights_base_7b", "nbsp_check", "d2_beside")}
    diffs = {
        "weights_control_7b": compare(wc, ref["weights_control_7b"], "weights_control_7b"),
        "weights_base_7b": compare(wb, ref["weights_base_7b"], "weights_base_7b"),
        "nbsp_check": compare(nb, ref["nbsp_check"], "nbsp_check"),
        "d2_beside": compare(db, ref["d2_beside"], "d2_beside"),
    }
    payload = dict(source_ref=REF, closed_commit=CLOSED_SHA,
                   note="Independent recount from raw committed CSV; no import of bits_support/bits_analyze. "
                        "The closed who-pays data are in weights_base_7b.json (weights 7B vs base) and the sibling blocks of d2_beside.json (cache 4B/9B/7B both corpora); there is no separate who_pays.json.",
                   weights_control_7b=wc, weights_base_7b=wb, nbsp_check=nb, d2_beside=db,
                   comparison={k: len(v) for k, v in diffs.items()}, diffs={k: v[:20] for k, v in diffs.items()})
    pathlib.Path(a.out).write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", a.out, "| diffs:", payload["comparison"])
    for k, ds in diffs.items():
        for d in ds[:5]:
            print(" DIFF", k, d)
    print("weights_control: effect", wc["effect"], "largest contrast", wc["largest untaught contrast"],
          "diff", wc["effect - largest contrast"], "verdicts", wc["verdict_DE"], wc["verdict_PL"])
    print("weights_base: PL cheaper", wb["PL cheaper in Bielik vs base"], "DE cheaper", wb["DE cheaper in LeoLM vs base"],
          "share cheaper", wb["share cheaper"])
    print("nbsp all7 Q4KM", nb["all seven"]["Q4_K_M against cache"]["point"],
          "without PL/CS", nb["without Polish and Czech"]["Q4_K_M against cache"]["point"])
    for c in ("ntrex", "wmt24pp"):
        for k in ("all", "without PLLuM", "bases that are not Gemma", "Gemma bases"):
            v = db[f"{c} | {k}"]
            print(f"d2_beside {c} | {k}: pairs={v['pairs']} did={v['did']['point']:.6f} [{v['did']['lo']:.6f},{v['did']['hi']:.6f}] drop={v['drop']['point']:.6f} verdict={v['verdict']}")
        for size in ("4b", "9b", "7b"):
            s = db[f"{c} | siblings {size}"]
            print(f"who_pays {c} {size}: own={s['taught_language_became_cheaper']['point']:.6f} lost={s['the_same_language_became_dearer_in_the_sibling']['point']:.6f}")
    return 0 if all(len(v) == 0 for v in diffs.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
