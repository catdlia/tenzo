"""Download the weights of one registered model at its pinned revision, only what transformers reads: python fetch.py MODEL"""
import os
import sys

sys.path.insert(0, os.path.expanduser("~/tenzo/scripts"))
import big_measure  # noqa: F401,E402  (registers the large models)
import bits_measure as B  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

repo, rev, *_ = B.MODELS[sys.argv[1]]
print(snapshot_download(repo, revision=rev, allow_patterns=["*.json", "model*.safetensors", "tokenizer*"], max_workers=8))
