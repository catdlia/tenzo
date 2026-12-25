#!/usr/bin/env python3
"""D-A12 (core, 25 Dec): files that gguf_kl.py does not fetch by itself. No code of the order is changed.
  da12_prep.py vocab        tokenizer.model of BgGPT-9B beside the vocabulary files of MamayLM-9B (it ships none; same 256000 pieces)
  da12_prep.py hf MODEL     the weights of one model into w12/MODEL/hf (leolm-7b: .bin, it has no safetensors; mamaylm-9b: plus that
                            tokenizer.model)
  da12_prep.py all          hf for the six models, beside the build
  da12_prep.py note MODEL META.json   what did not come from the model's own repository, or not as usual, into the meta.json (core, 25.12)"""
import hashlib
import json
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


N = pathlib.Path("/content/w12_inputs")      # outside the model directories, which the script removes
SIX = ("bggpt-9b", "mamaylm-9b", "bielik-7b", "leolm-7b", "bggpt-4b", "mamaylm-4b")


def hf(m):
    d = W / m / "hf"
    if (W / m / "f16.gguf").exists():
        print("DA12PREP", m, "f16 is there already", flush=True)
        return
    repo, rev = MODELS[m][:2]
    snapshot_download(repo, revision=rev, local_dir=d, allow_patterns=(["*.bin"] if m == "leolm-7b" else ["*.safetensors"]) + TOK)
    N.mkdir(exist_ok=True)
    if m == "leolm-7b":
        files = {}
        for p in sorted(d.glob("*.bin")):
            h = hashlib.sha256()
            with open(p, "rb") as f:
                while b := f.read(1 << 24):
                    h.update(b)
            files[p.name] = h.hexdigest()
        (N / f"{m}.json").write_text(json.dumps(dict(weights="pytorch .bin of the model's repository (no safetensors there), fetched before the script",
                                                     repo=repo, revision=rev, sha256=files)))
    if m == "mamaylm-9b":
        sp_into(d)
        (N / f"{m}.json").write_text(json.dumps({"tokenizer.model": dict(
            why="the repository ships none and the Gemma-2 converter needs it", repo=MODELS["bggpt-9b"][0], revision=MODELS["bggpt-9b"][1], sha256=SP_SHA,
            difference="256000 pieces equal the model's tokenizer.json except id 226: <0x09> against a tab (the usual writing of that byte)")}))
    print("DA12PREP", m, "ready", sorted(p.name for p in d.iterdir() if p.suffix in (".bin", ".safetensors")), flush=True)


if sys.argv[1] == "vocab":
    sp_into(W / "vocab_mamaylm-9b")
elif sys.argv[1] == "hf":
    hf(sys.argv[2])
elif sys.argv[1] == "all":
    for m in SIX:
        hf(m)
else:
    m, meta = sys.argv[2], pathlib.Path(sys.argv[3])
    if (N / f"{m}.json").exists():
        d = json.loads(meta.read_text())
        d["cloud_inputs"] = json.loads((N / f"{m}.json").read_text())
        meta.write_text(json.dumps(d, indent=1) + "\n")
        print("DA12PREP noted the inputs of", m, flush=True)
