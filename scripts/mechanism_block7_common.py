#!/usr/bin/env python3
"""Shared helpers for block 7 of results/2026-12-22_mechanism/PLAN.md (new architectures, task 1-4)."""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import mechanism_tensors as MT  # noqa: E402

TEXTS_SHA256 = "3bd716b332e2e8d49d03bf50a7a9995c3d3bcc0d92292812fff9b3d7d134f2c7"

MODELS = {
    "qwen3-0.6b": dict(repo="Qwen/Qwen3-0.6B", rev="c1899de289a04d12100db370d81485cdf75e47ca", bos=151643, arch="qwen3"),
    "qwen3-1.7b": dict(repo="Qwen/Qwen3-1.7B", rev="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e", bos=151643, arch="qwen3"),
    "qwen3-4b": dict(repo="Qwen/Qwen3-4B", rev="1cfa9a7208912126459214e8b04321603b3df60c", bos=151643, arch="qwen3"),
    "qwen3-8b": dict(repo="Qwen/Qwen3-8B", rev="b968826d9c46dd6066d109eabc6255188de91218", bos=151643, arch="qwen3"),
    "apertus-8b": dict(repo="swiss-ai/Apertus-8B-2509", rev="3162c99675aa588097cecd4a24b9aa1f712af477", bos=1, arch="apertus"),
    "granite-3.3-8b": dict(repo="ibm-granite/granite-3.3-8b-base", rev="cfb7adb44a974653cbb2ff883653971c54dba578", bos=0, arch="granite"),
    "llama-3.2-3b": dict(repo="unsloth/Llama-3.2-3B", rev="d4446454d87d51aa42e1fb174f25acc5f8762331", bos=128000, arch="llama"),
    "gemma-3-4b": dict(repo="unsloth/gemma-3-4b-pt", rev="52aba93981c6ad7712b030eb6dd496ece1d279d6", bos=2, arch="gemma3"),
}
LANG_FIELDS = {"en": "en_text", "uk": "uk_text", "el": "el_text"}


def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_texts(texts_path, check_sha: bool = True) -> dict:
    p = pathlib.Path(texts_path)
    got = sha256_file(p)
    if check_sha:
        assert got == TEXTS_SHA256, f"texts sha mismatch: {got}"
    d = json.loads(p.read_text(encoding="utf-8"))
    assert len(d["windows"]) == 32
    return d


def fetch_tokenizer_json(name: str, cache_dir: str = "/tmp/mech_b7_tok") -> tuple[pathlib.Path, str]:
    m = MODELS[name]
    d = pathlib.Path(cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}_tokenizer.json"
    raw = MT.fetch_tokenizer_bytes(m["repo"], m["rev"])
    p.write_bytes(raw)
    return p, hashlib.sha256(raw).hexdigest()


def tokenize_model(name: str, texts_path, langs=("en", "uk", "el"), n_windows: int = 32):
    """Deterministic ids: explicit model BOS + tokenizer(add_special_tokens=False); returns seqs, meta."""
    from tokenizers import Tokenizer
    m = MODELS[name]
    texts = load_texts(texts_path)
    tok_p, tok_sha = fetch_tokenizer_json(name)
    tok = Tokenizer.from_file(str(tok_p))
    out = {lg: [] for lg in langs}
    for w in texts["windows"][:n_windows]:
        for lg in langs:
            ids = [int(m["bos"])] + [int(x) for x in tok.encode(w[LANG_FIELDS[lg]], add_special_tokens=False).ids]
            out[lg].append(ids)
    meta = dict(model=name, repo=m["repo"], revision=m["rev"], arch=m["arch"], bos=m["bos"],
                tokenizer_sha256=tok_sha, texts_sha256=TEXTS_SHA256, n_windows=n_windows)
    meta["ids"] = {lg: dict(n_windows=len(out[lg]), n_tokens_sum=int(sum(len(s) - 1 for s in out[lg])),
                            lengths=[len(s) for s in out[lg]],
                            sha256=hashlib.sha256(("\n".join(" ".join(map(str, s)) for s in out[lg]) + "\n").encode()).hexdigest())
                   for lg in langs}
    return out, meta


def write_ids(path, seqs) -> str:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(" ".join(map(str, s)) for s in seqs) + "\n", encoding="utf-8")
    return sha256_file(path)


def boot_rel(B, A, n_windows: int, seed: int = 0, boot: int = 10000):
    """Paired bootstrap of rel = 100*(NLL_arm - NLL_base)/NLL_base over windows (same rule as PLAN §6)."""
    B = np.asarray(B, float); A = np.asarray(A, float)
    D = A - B
    idx = np.random.default_rng(seed).integers(0, n_windows, size=(boot, n_windows))
    rel = 100.0 * D.sum() / B.sum()
    rb = 100.0 * D[idx].sum(1) / B[idx].sum(1)
    return float(rel), float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5)), rb


def rel_arrays_from_scores(pb, pa, n_windows: int):
    import mechanism_common as C
    b, a = C.read_scores(pb), C.read_scores(pa)
    assert sorted(b) == sorted(a) == list(range(n_windows)), (pb, pa)
    B = np.array([-b[w].sum() for w in range(n_windows)])
    A = np.array([-a[w].sum() for w in range(n_windows)])
    return B, A
