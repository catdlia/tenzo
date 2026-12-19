"""Online mode (PLAN 9b): score a GGUF on grid C or G for a list of languages and write section-6 rows.

The scorer is tools/llamacpp_score (T53) called directly, so that the rotation state of every run can be checked in its own log:
`rot off` runs set LLAMA_ATTN_ROT_DISABLE=1 and must print "attention rotation force disabled" and `n_rot_k = 0`; `rot on` runs
must not print the first line. A run that fails the check raises. `run` is injectable (tests use a fake scorer).
"""
from __future__ import annotations

import csv
import itertools
import os
import pathlib
import subprocess

import numpy as np

from . import stats
from .core import FIELDS, norm_lang

GRID_C = [("f16", "f16")] + [(k, v) for k, v in (("q8_0", "q8_0"), ("q8_0", "q4_0"), ("q4_0", "f16"), ("f16", "q4_0"), ("q4_0", "q4_0"))]
TYPES = ["f16", "q8_0", "q5_1", "q4_0"]
BITS = {"f16": 16.0, "q8_0": 8.5, "q5_1": 6.0, "q4_0": 4.5}
BLOCK = 256


def grid(name: str) -> list[tuple[str, str, str]]:
    """[(rot, K, V)]: C = 11 configurations, G = 31 (PLAN section 2)."""
    pairs = GRID_C[1:] if name == "C" else [p for p in itertools.product(TYPES, TYPES) if p != ("f16", "f16")]
    return [("na", "f16", "f16")] + [(rot, k, v) for k, v in pairs for rot in ("on", "off")]


def default_run(cmd, env):
    return subprocess.run(cmd, env=env, capture_output=True, text=True)


def check_rotation(stderr: str, rot: str) -> None:
    forced_off = "attention rotation force disabled" in stderr
    if rot == "off" and not (forced_off and "n_rot_k = 0" in stderr):
        raise RuntimeError("rot-off run, but the log does not show disabled rotation (force disabled + n_rot_k = 0)")
    if rot == "on" and forced_off:
        raise RuntimeError("rot-on run, but the log says rotation is force disabled (is LLAMA_ATTN_ROT_DISABLE set in the environment?)")


def ids_n_ctx(path) -> int:
    """Smallest multiple of 256 holding the longest window of an ids file (tokens include BOS as written)."""
    lens = [len(ln.split()) for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lens:
        raise ValueError(f"empty ids file: {path}")
    longest = max(lens)
    return ((longest + BLOCK - 1) // BLOCK) * BLOCK


def score(binary, gguf, name, ids: dict, rot, k, v, out_dir, threads=0, ngl=0, backend="cpu", wtype="", run=default_run):
    """Run the scorer for one configuration over all languages; score files land in out_dir (format of T53)."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {kk: vv for kk, vv in os.environ.items() if kk != "LLAMA_ATTN_ROT_DISABLE"}
    if rot == "off":
        env["LLAMA_ATTN_ROT_DISABLE"] = "1"
    cmd = [str(binary), "--model", str(gguf), "--name", name, "--out", str(out_dir), "--kv", f"{k}/{v}",
           "--threads", str(threads or os.cpu_count() or 1), "--n-gpu-layers", str(ngl), "--backend", backend]
    cmd += [x for lang, p in ids.items() for x in ("--ids", f"{lang}={p}")]
    if wtype:
        cmd += ["--wtype", wtype]
    r = run(cmd, env)
    if r.returncode != 0:
        raise RuntimeError(f"scorer failed ({r.returncode}): {r.stderr[-400:]}")
    if rot != "na":
        check_rotation(r.stderr, rot)
    return r.stderr


def rows_from_scores(score_root, model, weights, device, engine_commit, langs, chars: dict, bytes_per_token: dict, grid_cfgs,
                     v1="pass", v2lite="pass", source="kvselect-online", hf_repo="", hf_revision="", n_ctx=None):
    """score_root/<rot-dir>/<K>_<V>_<lang>.txt -> section-6 rows with the T53 statistics (stats.py)."""
    root = pathlib.Path(score_root)
    base = {l: stats.read_score(root / "na" / f"f16_f16_{l}.txt") for l in langs}
    n = len(next(iter(base.values()))[0])
    idx = stats.boot_idx(n)

    def ctx_of(lang: str, hdr: dict):
        v = (hdr or {}).get("n_ctx")
        if v not in (None, ""):
            try:
                return int(float(v))
            except (TypeError, ValueError):
                pass
        v = (n_ctx or {}).get(lang, "")
        try:
            return int(float(v)) if v not in (None, "") else ""
        except (TypeError, ValueError):
            return v

    rows = []
    for rot, k, v in grid_cfgs:
        d = root / ("na" if (k, v) == ("f16", "f16") else rot)
        sc = {l: stats.read_score(d / f"{k}_{v}_{l}.txt") for l in langs}
        for l in langs:
            nt, nll, hdr = sc[l]
            bnt, bnll, bhdr = base[l]
            rel = stats.rel_stats(bnll, nll, idx)
            dn = stats.dnll_char_stats(bnll, nll, chars[l], idx)
            R = (0.0, 0.0, 0.0) if norm_lang(l) == "eng" else stats.gap_stats(bnll, nll, base[next(x for x in langs if norm_lang(x) == "eng")][1],
                                                                              sc[next(x for x in langs if norm_lang(x) == "eng")][1], idx)
            rows.append({"source": source, "model": model, "hf_repo": hf_repo, "hf_revision": hf_revision, "weights": weights, "device": device,
                         "engine_commit": engine_commit, "rot": rot if (k, v) != ("f16", "f16") else "na", "K": k, "V": v, "lang": l,
                         "n_windows": n, "n_tokens": int(nt.sum()), "n_chars": int(np.sum(chars[l])), "nll_base": float(bnll.sum()),
                         "nll": float(nll.sum()), "rel": rel[0], "rel_lo": rel[1], "rel_hi": rel[2], "dnll_char": dn[0],
                         "dnll_char_lo": dn[1], "dnll_char_hi": dn[2], "R": R[0], "R_lo": R[1], "R_hi": R[2],
                         "bytes_per_token": bytes_per_token[(k, v)], "v1": v1, "v2lite": v2lite,
                         "n_ctx": ctx_of(l, hdr if hdr else bhdr)})
    return rows


def write_rows(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)


def run_online(binary, gguf, model, langs, ids: dict, chars: dict, grid_name, out_dir, n_layer, n_kv_head, head_dim,
               weights="Q8_0", device="cpu", engine_commit="", run=default_run, **kw):
    out_dir = pathlib.Path(out_dir)
    cfgs = grid(grid_name)
    langs = list(langs)
    nctx = {l: ids_n_ctx(ids[l]) for l in langs}
    # A1: n_ctx is per (model, language); group the languages by their n_ctx so every invocation uses the right context.
    buckets: dict[int, list[str]] = {}
    for l in langs:
        buckets.setdefault(nctx[l], []).append(l)
    for rot, k, v in cfgs:
        d = out_dir / ("na" if (k, v) == ("f16", "f16") else rot)
        for nc in sorted(buckets):
            sub = {l: ids[l] for l in buckets[nc]}
            score(binary, gguf, model, sub, rot, k, v, d, wtype=weights, run=run, **kw)
    bpt = {(k, v): n_layer * n_kv_head * head_dim * (BITS[k] + BITS[v]) / 8 for _, k, v in cfgs}
    rows = rows_from_scores(out_dir, model, weights, device, engine_commit, langs, chars, bpt, cfgs, n_ctx=nctx)
    write_rows(rows, out_dir / "rows.csv")
    return rows
