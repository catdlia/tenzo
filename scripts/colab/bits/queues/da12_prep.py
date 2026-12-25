#!/usr/bin/env python3
"""D-A12 (core, 25 Dec): files that gguf_kl.py does not fetch by itself. No code of the order is changed.
  da12_prep.py vocab        tokenizer.model of BgGPT-9B beside the vocabulary files of MamayLM-9B (it ships none; same 256000 pieces)
  da12_prep.py hf MODEL     mamaylm-9b: its snapshot plus that tokenizer.model; leolm-7b: the .bin weights (it has no safetensors); others: nothing"""
import hashlib
import pathlib
import shutil
import sys

from bits_measure import MODELS
from huggingface_hub import hf_hub_download, snapshot_download

W = pathlib.Path("/content/w12")
TOK = ["*.json", "*.model", "*.txt", "*.jinja"]
SP_SHA = "61a7b147390c64585d6c3543dd6fc636906c9af3865a5548f27f31aee1d4c8e2"


def sp_into(d):
    repo, rev = MODELS["bggpt-9b"][:2]
    f = hf_hub_download(repo, "tokenizer.model", revision=rev)
    assert hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest() == SP_SHA, "tokenizer.model is not the checked file"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(f, d / "tokenizer.model")
    print("DA12PREP tokenizer.model of bggpt-9b ->", d, flush=True)


if sys.argv[1] == "vocab":
    sp_into(W / "vocab_mamaylm-9b")
else:
    m = sys.argv[2]
    d = W / m / "hf"
    if (W / m / "f16.gguf").exists():
        print("DA12PREP", m, "f16 is there already", flush=True)
    elif m in ("mamaylm-9b", "leolm-7b"):
        repo, rev = MODELS[m][:2]
        snapshot_download(repo, revision=rev, local_dir=d, allow_patterns=(["*.bin"] if m == "leolm-7b" else ["*.safetensors"]) + TOK)
        if m == "mamaylm-9b":
            sp_into(d)
        print("DA12PREP", m, "downloaded", sorted(p.name for p in d.iterdir() if p.suffix in (".bin", ".safetensors")), flush=True)
