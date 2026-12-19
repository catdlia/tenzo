#!/usr/bin/env python3
"""E13 covariates.csv: architecture and size facts per model, read from the checkpoints, not from memory.

* n_layer, n_kv_head, head_dim: config.json (text_config for multimodal Gemma-3; head_dim = hidden/heads if absent).
  The source and sha256 of the local config.json are recorded per row (`arch_source`, `config_sha256_16`).
* params: sum of the element counts of all tensors in the safetensors header(s) (HTTP range reads, no weights downloaded),
  vision tower / projector excluded. EuroLLM-1.7B (gated, .bin only): tensor shapes from the local checkpoint.
* qk_norm, qkv_bias: presence of `layers.0.self_attn.{q,k}_norm` / `{q,k,v}_proj.bias` tensors in the checkpoint
  (`arch_evidence` says where).
* pretrain_tokens: a number transcribed from the model card or paper named in `tokens_source` (a URL); `unknown` when
  neither states it for this model (derived/continued-pretrained models are `unknown` on purpose: the base figure is in
  `tokens_note`), with `tokens_scope` and `tokens_note` giving the exact scope/wording.
Also writes kv_bytes_per_model.csv (bytes of KV per token for all 16 (K, V) pairs, plan formula).
Network: only public Hub metadata and headers; no token is used.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import pathlib
import struct
import sys
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import e13_registry as R  # noqa: E402
from e13_kv_bytes import bytes_per_token  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "2026-12-20_e13"
HUB = "https://huggingface.co"

QWEN25 = ("1.8e13", "technical report (family-level)", "https://arxiv.org/abs/2412.15115",
          "Qwen2.5 Technical Report: pre-training data scaled from 7T to 18T tokens; per-size figure not separately stated")
LLAMA32 = ("9e12", "model card (upper bound)", "https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD.md",
           "official model card: pretrained on up to 9 trillion tokens")
LLAMA31 = ("1.5e13", "model card (approximate)", "https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md",
           "official model card: pretrained on ~15 trillion tokens")
G2 = "https://arxiv.org/abs/2408.00118"
SPECTRA = ("3e11", "paper", "https://arxiv.org/abs/2407.12327",
           "Spectra paper: all TriLM/FloatLM models trained on the same 300B-token dataset")


def qwen3(repo: str):
    return ("3.6e13", "model card (family-level)", f"https://huggingface.co/{repo}",
            "model card: Qwen3 pre-trained on 36 trillion tokens across 119 languages")


TOKENS = {
    "qwen2.5-1.5b": QWEN25, "qwen2.5-0.5b": QWEN25, "qwen2.5-3b": QWEN25, "qwen2.5-7b": QWEN25,
    "qwen2.5-14b": QWEN25, "qwen2.5-32b": QWEN25,
    "qwen3-0.6b-base": qwen3("Qwen/Qwen3-0.6B-Base"),
    "qwen3-1.7b-base": qwen3("Qwen/Qwen3-1.7B-Base"),
    "qwen3-4b-base": qwen3("Qwen/Qwen3-4B-Base"),
    "qwen3-8b-base": qwen3("Qwen/Qwen3-8B-Base"),
    "qwen3-8b-base-nobos": qwen3("Qwen/Qwen3-8B-Base"),
    "llama-3.2-1b": LLAMA32, "llama-3.2-3b": LLAMA32, "llama-3.1-8b": LLAMA31,
    "gemma-3-1b-pt": ("2e12", "model card", "https://huggingface.co/google/gemma-3-1b-pt",
                      "model card: 1B model trained with 2 trillion tokens"),
    "gemma-3-4b-pt": ("4e12", "model card", "https://huggingface.co/google/gemma-3-4b-pt",
                      "model card: 4B model trained with 4 trillion tokens"),
    "gemma-3-12b-it": ("1.2e13", "model card (base pretraining)", "https://huggingface.co/google/gemma-3-12b-it",
                       "model card: 12B model trained with 12 trillion tokens (pretraining of the base; this is the IT model)"),
    "gemma-2-9b-it": ("8e12", "paper", G2,
                      "Gemma 2 report section 3.1: 9B model trained on 8 trillion tokens (IT model of that base)"),
    "gemma-2-27b-it": ("1.3e13", "paper", G2,
                       "Gemma 2 report section 3.1: 27B model trained on 13 trillion tokens (IT model of that base)"),
    "eurollm-1.7b": ("4e12", "paper", "https://arxiv.org/abs/2409.16235",
                     "EuroLLM paper: pre-train EuroLLM-1.7B on 4 trillion tokens"),
    "eurollm-9b-instruct": ("4e12", "paper", "https://arxiv.org/abs/2506.04079",
                            "EuroLLM-9B technical report: pre-train EuroLLM-9B on approximately 4 trillion tokens "
                            "(IT model of that base)"),
    "olmo-2-0425-1b": ("4.05e12", "model card", "https://huggingface.co/allenai/OLMo-2-0425-1B",
                       "model card: Pretraining Stage 1 4 trillion + Stage 2 50B tokens (sum 4.05T)"),
    "olmo-2-1124-7b": ("4.05e12", "paper", "https://arxiv.org/abs/2501.00656",
                       "paper: total 4.05 trillion tokens (3.90T pretraining stage + mid-training); model card table: "
                       "Stage 1 4T + Stage 2 50B"),
    "smollm2-1.7b": ("1.1e13", "model card", "https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B",
                     "model card: Pretraining tokens 11T"),
    "mamaylm-gemma-2-9b-it-v0.1": ("unknown", "", "https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-2-9B-IT-v0.1",
                                    "model card: continued pre-training of Gemma-2-9B-IT on 75B tokens (UK+EN); "
                                    "base Gemma-2-9B 8T (arXiv:2408.00118); total not stated"),
    "bggpt-gemma-2-9b-it-v1.0": ("unknown", "", "https://huggingface.co/INSAIT-Institute/BgGPT-Gemma-2-9B-IT-v1.0",
                                  "model card: continued pre-training of Gemma-2-9B-IT on ~100B tokens (85B BG); "
                                  "base Gemma-2-9B 8T (arXiv:2408.00118); total not stated"),
    "bggpt-gemma-2-27b-it-v1.0": ("unknown", "", "https://huggingface.co/INSAIT-Institute/BgGPT-Gemma-2-27B-IT-v1.0",
                                   "model card: continued pre-training of Gemma-2-27B-IT on ~100B tokens (85B BG); "
                                   "base Gemma-2-27B 13T (arXiv:2408.00118); total not stated"),
    "mamaylm-gemma-3-12b-it-v1.0": ("unknown", "", "https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-12B-IT-v1.0",
                                     "model card: continued pre-training of Gemma-3-12B; token amount not stated in card"),
    "lapa-12b-pt": ("unknown", "", "https://huggingface.co/lapa-llm/lapa-12b-pt",
                    "model card: continued pre-training/adaptation of Gemma-3-12B; token amount not stated in card"),
    "mistral-7b-v0.3": ("unknown", "", "https://huggingface.co/mistralai/Mistral-7B-v0.3",
                        "model card does not state token count"),
    "spectra-trilm-1.5b": SPECTRA, "spectra-floatlm-1.5b": SPECTRA,
    "spectra-trilm-2.4b": SPECTRA, "spectra-floatlm-2.4b": SPECTRA,
    "bitnet-b1.58-2b": ("4e12", "paper", "https://arxiv.org/abs/2504.12285",
                        "BitNet b1.58 2B4T technical report: trained on a corpus of 4 trillion tokens (model card also states 4T)"),
}


def get(url: str, rng: str | None = None) -> bytes:
    req = urllib.request.Request(url, headers={"Range": rng} if rng else {})
    return urllib.request.urlopen(req, timeout=60).read()


def hub_json(repo: str):
    return json.loads(get(f"{HUB}/api/models/{repo}"))


def st_header(repo: str, fname: str, rev: str) -> dict:
    url = f"{HUB}/{repo}/resolve/{rev}/{fname}"
    n = struct.unpack("<Q", get(url, "bytes=0-7"))[0]
    return json.loads(get(url, f"bytes=8-{7 + n}"))


def tensors_of(repo: str, rev: str, siblings: list[str]) -> dict[str, list[int]] | None:
    names = [s for s in siblings if s.endswith(".safetensors") and "consolidated" not in s]
    if not names:
        return None
    out = {}
    for f in sorted(names):
        for k, v in st_header(repo, f, rev).items():
            if k != "__metadata__":
                out[k] = v["shape"]
    return out


def local_bin_tensors(slug: str) -> dict[str, list[int]]:
    import torch
    sd = torch.load(pathlib.Path.home() / "tenzo-refs" / "hf" / "eurollm-1.7b" / "pytorch_model.bin",
                    map_location="meta", mmap=True, weights_only=True)
    return {k: list(v.shape) for k, v in sd.items()}


def analyse(slug: str, repo: str):
    d = R.HF_DIR / repo.replace("/", "__")
    d.mkdir(parents=True, exist_ok=True)
    cfgp = d / "config.json"
    if not cfgp.exists():
        cfgp.write_bytes(get(f"{HUB}/{repo}/resolve/main/config.json"))
    cfg_bytes = cfgp.read_bytes()
    cfg = json.loads(cfg_bytes.decode("utf-8"))
    tc = cfg.get("text_config", cfg)
    heads = tc["num_attention_heads"]
    arch = {"n_layer": tc["num_hidden_layers"], "n_kv_head": tc.get("num_key_value_heads", heads),
            "head_dim": tc.get("head_dim") or tc["hidden_size"] // heads}
    cfg_sha16 = hashlib.sha256(cfg_bytes).hexdigest()[:16]
    apif = d / "api.json"
    info = json.loads(apif.read_text()) if apif.exists() else {}
    if not info.get("siblings_st"):
        try:
            h = hub_json(repo)
            info = {"sha": h.get("sha"), "gated": h.get("gated"), "siblings_st": [s["rfilename"] for s in h.get("siblings", [])]}
            apif.write_text(json.dumps(info))
        except Exception as e:  # gated: keep what we have
            info.setdefault("siblings_st", [])
            print("  hub api failed", repo, e)
    rev = info.get("sha") or "main"
    try:
        ts = tensors_of(repo, rev, info["siblings_st"])
        ev = "safetensors header @" + rev[:12]
    except Exception as e:
        print("  header failed", repo, e)
        ts = None
    if ts is None and slug == "eurollm-1.7b":
        ts, ev = local_bin_tensors(slug), "local pytorch_model.bin (T53 copy), shapes only"
    if ts is None:
        return {**arch, "params": "", "qk_norm": "", "qkv_bias": "", "evidence": "NO tensor list: " + repo,
                "revision": rev, "arch_source": f"config.json @{rev} (sha256_16 {cfg_sha16})",
                "config_sha256_16": cfg_sha16}
    lm = {k: v for k, v in ts.items() if not any(x in k for x in ("vision", "multi_modal_projector", "visual."))}
    params = sum(math.prod(v) for v in lm.values())
    l0 = [k for k in lm if ".layers.0.self_attn." in k or ".h.0.attn." in k]
    qk = any(("q_norm" in k or "k_norm" in k) for k in l0)
    bias = {x: any(k.endswith(f"{x}_proj.bias") for k in l0) for x in "qkv"}
    assert l0, f"no layer-0 attention tensors found for {slug}"
    return {**arch, "params": params, "qk_norm": "yes" if qk else "no",
            "qkv_bias": "yes" if all(bias.values()) else ("no" if not any(bias.values()) else "partial:" + "".join(x for x in bias if bias[x])),
            "evidence": ev, "revision": rev, "arch_source": f"config.json @{rev} (sha256_16 {cfg_sha16})",
            "config_sha256_16": cfg_sha16}


def main() -> int:
    roster = [(s, v[0], ",".join(x for x, ch in (("G", "G"), ("S", "S"), ("L", "L")) if ch in v[1])) for s, v in R.MODELS.items()]
    roster += [(s, v[0], v[1]) for s, v in R.MEASURED_EXTRA.items()]
    rows, kv_rows = [], []
    for slug, repo, tag in roster:
        print(slug, repo, flush=True)
        a = analyse(slug, repo)
        tk = TOKENS.get(slug, ("unknown", "", "", "not looked up in TOKENS"))
        known = tk[0] != "unknown"
        rows.append({"model": slug, "hf_repo_arch": repo, "hf_revision": a["revision"], "sets_or_source": tag,
                     "n_layer": a["n_layer"], "n_kv_head": a["n_kv_head"], "head_dim": a["head_dim"],
                     "params": a["params"], "qk_norm": a["qk_norm"], "qkv_bias": a["qkv_bias"],
                     "arch_source": a["arch_source"], "config_sha256_16": a["config_sha256_16"],
                     "arch_evidence": a["evidence"],
                     "pretrain_tokens": tk[0], "tokens_scope": tk[1], "tokens_source": tk[2], "tokens_note": tk[3],
                     "tokens_per_param": f"{float(tk[0]) / a['params']:.1f}" if known and a["params"] else "unknown"})
        kv_rows.append({"model": slug, "n_layer": a["n_layer"], "n_kv_head": a["n_kv_head"], "head_dim": a["head_dim"],
                        **{f"{k}/{v}": bytes_per_token(a["n_layer"], a["n_kv_head"], a["head_dim"], k, v)
                           for k in R.KV_BITS for v in R.KV_BITS}})
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rr in (("covariates.csv", rows), ("kv_bytes_per_model.csv", kv_rows)):
        with open(OUT / name, "w", newline="") as f:
            w = csv.DictWriter(f, list(rr[0]))
            w.writeheader()
            w.writerows(rr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
