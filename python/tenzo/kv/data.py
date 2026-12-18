"""Token-id files, parallel evaluation windows and character offsets.

An ids file has one window per line: space-separated token ids, BOS first. The number of scored tokens in a window is
its length minus one.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np
import torch


def read_ids(path) -> list[list[int]]:
    return [list(map(int, ln.split())) for ln in pathlib.Path(path).read_text(encoding="utf-8").splitlines() if ln.strip()]


def write_ids(path, seqs) -> str:
    """Write an ids file and return its full sha256."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(" ".join(map(str, s)) for s in seqs) + "\n", encoding="utf-8")
    return file_sha256(path)


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def encode_parallel_windows(texts_json, tokenizer_json, bos_id: int, langs=("en", "uk"), meta_json=None,
                            max_scored: int | None = None) -> dict[str, list[list[int]]]:
    """Tokenize parallel windows ({"windows": [{"wid", "en_text", "uk_text", ...}]}) with a `tokenizer.json`.

    Every window starts with `bos_id`; no other special tokens are added. If `meta_json` is given (the committed
    flores_windows_meta.json), the texts are checked against its sha256 prefixes, so a different or re-cut text file
    is an error. A window longer than `max_scored` is an error: windows are never truncated silently.
    """
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_json))
    windows = json.loads(pathlib.Path(texts_json).read_text(encoding="utf-8"))["windows"]
    if meta_json is not None:
        meta = json.loads(pathlib.Path(meta_json).read_text(encoding="utf-8"))["windows"]
        assert len(meta) == len(windows), (len(meta), len(windows))
        for w, m in zip(windows, meta):
            assert int(w["wid"]) == int(m["wid"]), (w["wid"], m["wid"])
            for lang in langs:
                assert _sha16(w[f"{lang}_text"]) == m[f"{lang}_sha256_16"], f"text of window {w['wid']} {lang} differs"
    out: dict[str, list[list[int]]] = {lang: [] for lang in langs}
    for w in windows:
        for lang in langs:
            ids = tok.encode(w[f"{lang}_text"], add_special_tokens=False).ids
            if max_scored is not None:
                assert len(ids) <= max_scored, f"window {w['wid']} {lang}: {len(ids)} > {max_scored} tokens"
            out[lang].append([int(bos_id)] + list(ids))
    return out


# ---------------------------------------------------------------- character-budget window
def build_char_offsets(tok_json, seqs: list[list[int]], texts: list[str]):
    """Per sequence (start, end, length) character offsets of every position; position 0 is BOS."""
    from tokenizers import Tokenizer

    ft = Tokenizer.from_file(str(tok_json))
    out = []
    for s_ids, txt in zip(seqs, texts):
        enc = ft.encode(txt, add_special_tokens=False)
        assert enc.ids == s_ids[1:], f"Tokenizer mismatch vs .ids: {len(enc.ids)} vs {len(s_ids) - 1}"
        t_len = len(s_ids)
        c_arr = np.zeros(t_len, dtype=np.int32)
        e_arr = np.zeros(t_len, dtype=np.int32)
        l_arr = np.zeros(t_len, dtype=np.int32)
        for idx, (cs, ce) in enumerate(enc.offsets, start=1):
            c_arr[idx] = cs
            e_arr[idx] = ce
            l_arr[idx] = ce - cs
        out.append((c_arr, e_arr, l_arr))
    return out


def char_window_mask(c_arr: np.ndarray, e_arr: np.ndarray, char_budget: int, sinks: int = 4) -> torch.Tensor:
    t_len = len(c_arr)
    t_idx = np.arange(t_len)[:, None]
    s_idx = np.arange(t_len)[None, :]
    m = (s_idx <= t_idx) & ((s_idx < sinks) | (s_idx == t_idx) | ((e_arr[t_idx] - c_arr[s_idx]) <= char_budget))
    return torch.from_numpy(m)
