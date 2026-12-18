"""Score files, in the format of the committed results.

    # model=<name> kv=<scheme> lang=<lang> windows=<n> ids_sha256=<first 16 hex>
    w <window id> <scored tokens> <window NLL, %.9f>
    lp <per-token log-probabilities, %.9f>

The file name is `<scheme with ':' and '+' replaced by '_'>_<lang>.txt`. Scoring resumes: windows already present
in the file are kept.
"""
from __future__ import annotations

import functools
import pathlib
import time

from .data import file_sha256, read_ids


def scheme_file_stem(scheme: str) -> str:
    return scheme.replace(":", "_").replace("+", "_")


def load_existing(path) -> dict[int, tuple[str, str]]:
    path = pathlib.Path(path)
    done: dict[int, tuple[str, str]] = {}
    if not path.exists():
        return done
    cur = None
    for ln in path.read_text(encoding="utf-8").splitlines(keepends=True):
        if ln.startswith("w "):
            cur = ln
        elif ln.startswith("lp ") and cur is not None and ln.endswith("\n"):
            done[int(cur.split()[1])] = (cur, ln)
            cur = None
    return done


def write_sorted_scores(path, header: str, done_map: dict[int, tuple[str, str]], n_total: int) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(header.rstrip("\n") + "\n")
        for w in range(n_total):
            if w in done_map:
                f.write(done_map[w][0])
                f.write(done_map[w][1])
    tmp.replace(path)


def format_window(wid: int, lps: list[float]) -> tuple[str, str]:
    nll = -sum(lps)
    return f"w {wid} {len(lps)} {nll:.9f}\n", "lp " + " ".join(f"{x:.9f}" for x in lps) + "\n"


def score_windows(runner, ids_paths: dict, schemes: list[str], out_dir, model_name: str, chunk: int = 32,
                  max_windows: int = 0, fresh: bool = False, masks_by_scheme_lang: dict | None = None,
                  log=functools.partial(print, flush=True)) -> None:
    """Score every window of every language under every scheme and write one file per (scheme, language).

    `ids_paths` maps language to ids file. With `max_windows` > 0 only the first windows are scored; the header still
    records the size of the full ids file, as the old scripts did.
    """
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for scheme in schemes:
        runner.set_scheme(scheme)
        stem = scheme_file_stem(scheme)
        for lang, ids_path in ids_paths.items():
            wins = read_ids(ids_path)
            ids_sha = file_sha256(ids_path)[:16]
            out_path = out_dir / f"{stem}_{lang}.txt"
            header = f"# model={model_name} kv={scheme} lang={lang} windows={len(wins)} ids_sha256={ids_sha}"
            if not fresh and out_path.exists():
                first = out_path.read_text(encoding="utf-8").split("\n", 1)[0]
                assert first == header, f"{out_path} was written for other data:\n  {first}\n  {header}"
            done = {} if fresh else load_existing(out_path)
            n_limit = min(len(wins), max_windows) if max_windows > 0 else len(wins)
            todo = [w for w in range(n_limit) if w not in done]
            if not todo:
                log(f"[skip] {model_name} {scheme} {lang} already complete ({len(done)}/{n_limit})")
                continue
            masks = None if masks_by_scheme_lang is None else masks_by_scheme_lang.get((scheme, lang))
            log(f"[run] {model_name} {scheme} {lang}: {len(todo)} windows (chunk={chunk})")
            for b0 in range(0, len(todo), chunk):
                b_ids = todo[b0:b0 + chunk]
                res = runner.score_seqs([wins[w] for w in b_ids], None if masks is None else [masks[w] for w in b_ids])
                for w, lps in zip(b_ids, res):
                    done[w] = format_window(w, lps)
                write_sorted_scores(out_path, header, done, len(wins))
                log(f"  {model_name} {scheme:10s} {lang} {len(done):3d}/{n_limit} t={time.time() - t0:.0f}s")
