#!/usr/bin/env python3
"""Shared helpers for the mechanism blocks: WikiText calibration windows, score-file loading, paired bootstrap."""
from __future__ import annotations

import hashlib
import json
import pathlib
import urllib.request

import numpy as np

WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKITEXT_FILE = "wikitext-103-raw-v1/test-00000-of-00001.parquet"
WIKITEXT_URL = f"https://huggingface.co/datasets/{WIKITEXT_REPO}/resolve/{WIKITEXT_REV}/{WIKITEXT_FILE}"
CAL_N = 32
CAL_LEN = 512


def sha16(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def load_wikitext_calibration(tokenizer_source: str, revision: str | None = None, local_files_only: bool = False,
                              cache: str = "/tmp/mech_wikitext_test.parquet"):
    """32 non-overlapping 512-token windows of WikiText-103 raw test (no special tokens, no BOS), first 16384 tokens."""
    p = pathlib.Path(cache)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists() or p.stat().st_size == 0:
        req = urllib.request.Request(WIKITEXT_URL, headers={"User-Agent": "tenzo-klib-mechanism/1.0"})
        with urllib.request.urlopen(req, timeout=180) as r:
            p.write_bytes(r.read())
    import pyarrow.parquet as pq
    table = pq.read_table(str(p), columns=["text"])
    col = table.column("text").to_pylist()
    doc = "\n".join(x if x is not None else "" for x in col)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_source, revision=revision, local_files_only=local_files_only)
    ids = tok(doc, add_special_tokens=False)["input_ids"]
    need = CAL_N * CAL_LEN
    assert len(ids) >= need, f"WikiText test has {len(ids)} tokens < {need}"
    windows = [list(map(int, ids[i * CAL_LEN:(i + 1) * CAL_LEN])) for i in range(CAL_N)]
    meta = dict(repo=WIKITEXT_REPO, revision=WIKITEXT_REV, file=WIKITEXT_FILE, file_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                n_windows=CAL_N, window_len=CAL_LEN, n_tokens=need, text_sha256_16=sha16(doc[:4096] + doc[-4096:]),
                ids_sha256_16=sha16(" ".join(f"{w[0]}-{w[-1]}" for w in windows) + str(windows[0][:8])),
                tokenizer_class=tok.__class__.__name__, tokenizer_len=len(tok))
    return windows, meta


def read_scores(path) -> dict[int, np.ndarray]:
    out, cur, n = {}, None, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("w "):
                _, i, n_, _s = line.split()
                cur, n = int(i), int(n_)
            elif line.startswith("lp ") and cur is not None:
                lp = np.array(line.split()[1:], dtype=np.float64)
                assert len(lp) == n, (path, cur, len(lp), n)
                out[cur] = lp
    return out


def boot_stats(path_base, path_arm, n_windows=32, boot=10000, seed=0):
    """rel (%) of arm vs base with paired percentile bootstrap; returns point, lo, hi, arrays."""
    b, a = read_scores(path_base), read_scores(path_arm)
    assert sorted(a) == sorted(b) == list(range(n_windows)), (path_base, path_arm, sorted(b)[:3], sorted(a)[:3])
    B = np.array([-b[w].sum() for w in range(n_windows)])
    A = np.array([-a[w].sum() for w in range(n_windows)])
    D = A - B
    rel = 100.0 * D.sum() / B.sum()
    idx = np.random.default_rng(seed).integers(0, n_windows, size=(boot, n_windows))
    rb = 100.0 * D[idx].sum(1) / B[idx].sum(1)
    return dict(rel=float(rel), lo=float(np.percentile(rb, 2.5)), hi=float(np.percentile(rb, 97.5)),
                boot=rb, B=B, A=A, D=D, n_tokens=int(n_windows) and int(sum(len(v) - 1 for v in b.values())))
