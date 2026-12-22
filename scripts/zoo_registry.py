#!/usr/bin/env python3
"""Build results/2026-12-22_zoo/models.json (registry of the ZOO delayed sample, before any scoring run).

Queries the public Hugging Face API (no token), records exact repository/revision, shard SHA-256 digests, license,
gated flag, architecture from config.json, layers/KV heads/head_dim, QKV bias and QK-norm from tensor names, BOS policy,
family, and verifies that the architecture is supported by the pinned llama.cpp 7b923e6 converter/runtime.  Gated
repositories are used only through an ungated mirror whose every safetensors shard matches the official LFS SHA-256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import struct
import sys
import urllib.parse

import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "2026-12-22_zoo" / "models.json"
PIN = "7b923e60af99239b876f33c192b736623ab573cf"
API = "https://huggingface.co/api/models"

# One entry per name in PLAN_ZOO.md. `mirror` is used only when the official repository is gated; verified below.
SPECS = [
    # base (dense, base weights)
    dict(slug="prelude-9b", plan_name="Prelude 9B (OpenEuroLLM)", role="base", family="OpenEuroLLM",
         repo="openeurollm/prelude", bos=1,
         bos_source="config bos_token_id=1; tokenizer '<bos>' id 1 (add_bos_token=false, T53 convention bos_token_id)"),
    dict(slug="apertus-8b", plan_name="Apertus 8B", role="base", family="Apertus",
         repo="swiss-ai/Apertus-8B-2509", bos=1,
         bos_source="config bos_token_id=1; tokenizer '<s>' id 1 (add_bos_token=true)"),
    dict(slug="gemma-4-12b", plan_name="Gemma 4 12B", role="base", family="Gemma",
         repo="google/gemma-4-12B", bos=2,
         bos_source="text_config bos_token_id=2; tokenizer '<bos>' id 2 (same convention as survey gemma3)"),
    dict(slug="glm-4-9b", plan_name="GLM-4 9B", role="base", family="GLM",
         repo="zai-org/GLM-4-9B-0414", bos=None,
         bos_source="config has no bos_token_id and tokenizer_config bos_token=null; no BOS (V1 --bos -1)"),
    dict(slug="granite-3.3-8b", plan_name="Granite 3.3 8B", role="base", family="IBM Granite",
         repo="ibm-granite/granite-3.3-8b-base", bos=None,
         bos_source="tokenizer default (AutoTokenizer) and add_bos_token=false; no BOS (pre-data probe: BOS=0 poisons PPL; V1 --bos -1)"),
    dict(slug="phi-4-14b", plan_name="Phi-4 14B", role="base", family="Microsoft Phi",
         repo="microsoft/phi-4", bos=100257,
         bos_source="config bos_token_id=100257; tokenizer '<|endoftext|>' id 100257",
         base_weights_available=False, weights_variant="instruct/chat (only public release)",
         note="No separate base weights published; microsoft/phi-4 is the available fine-tuned release."),
    dict(slug="smollm3-3b", plan_name="SmolLM3 3B", role="base", family="HuggingFace SmolLM",
         repo="HuggingFaceTB/SmolLM3-3B-Base", bos=None,
         bos_source="tokenizer_config bos_token=null and config bos_token_id=null; no BOS (V1 --bos -1)"),
    dict(slug="falcon3-7b", plan_name="Falcon3 7B", role="base", family="TII Falcon",
         repo="tiiuae/Falcon3-7B-Base", bos=None,
         bos_source="tokenizer_config bos_token=null and config has no bos_token_id; no BOS (V1 --bos -1)"),
    dict(slug="ministral-3-8b", plan_name="Ministral 3 8B", role="base", family="Mistral",
         repo="mistralai/Ministral-3-8B-Base-2512", bos=1,
         bos_source="tokenizer '<s>' id 1 (add_bos_token=true); text_config has no bos_token_id",
         ignore_safetensors=["consolidated.safetensors"]),
    dict(slug="salamandra-7b", plan_name="Salamandra 7B", role="base", family="BSC Salamandra",
         repo="BSC-LT/salamandra-7b", bos=1,
         bos_source="config bos_token_id=1; tokenizer '<s>' id 1"),
    # targeted (Qwen family, outside means)
    dict(slug="qwen2-1.5b", plan_name="Qwen2-1.5B", role="targeted", family="Qwen",
         repo="Qwen/Qwen2-1.5B", bos=151643,
         bos_source="config bos_token_id=151643; tokenizer bos_token=null (same policy as E13 qwen group)"),
    dict(slug="qwen2-7b", plan_name="Qwen2-7B", role="targeted", family="Qwen",
         repo="Qwen/Qwen2-7B", bos=151643,
         bos_source="config bos_token_id=151643; tokenizer bos_token=null (same policy as E13 qwen group)"),
    dict(slug="bielik-1.5b-v3", plan_name="Bielik-1.5B-v3", role="targeted", family="Qwen",
         repo="cpral/Bielik-1.5B-v3-ungated", official_repo="speakleash/Bielik-1.5B-v3",
         official_gated=True, mirror_alt=["safestack/Bielik-1.5B-v3"], bos=1,
         bos_source="config bos_token_id=1; tokenizer '<s>' id 1",
         note="Official speakleash/Bielik-1.5B-v3 is gated=auto; ungated mirror used after shard SHA-256 check. "
              "Weights derive from Qwen2.5-1.5B (Polish adaptation) -> family Qwen."),
    # reserve, in order
    dict(slug="yi-1.5-9b", plan_name="Yi-1.5-9B", role="reserve", reserve_order=1, family="01.AI Yi",
         repo="01-ai/Yi-1.5-9B", bos=1,
         bos_source="config bos_token_id=1; tokenizer '<|startoftext|>' id 1 (add_bos_token=false)"),
    dict(slug="internlm2.5-7b", plan_name="InternLM2.5-7B", role="reserve", reserve_order=2, family="InternLM",
         repo="internlm/internlm2_5-7b", bos=1,
         bos_source="config bos_token_id=1; tokenizer '<s>' id 1 (add_bos_token=true)"),
    dict(slug="teuken-7b", plan_name="Teuken-7B", role="reserve", reserve_order=3, family="openGPT-X Teuken",
         repo="openGPT-X/Teuken-7B-base-v0.6", bos=1,
         bos_source="config bos_token_id=1; tokenizer SPTokenizer (tokenizer.model); verified by V1"),
    dict(slug="aya-expanse-8b", plan_name="Aya-Expanse-8B", role="reserve", reserve_order=4, family="Cohere Aya",
         repo="adamo1139/aya-expanse-8b-ungated", official_repo="CohereLabs/aya-expanse-8b",
         official_gated=True, bos=5,
         bos_source="config bos_token_id=5; tokenizer '<BOS_TOKEN>' id 5 (add_bos_token=true)",
         base_weights_available=False, weights_variant="post-trained/chat release (only public weights)",
         note="Official CohereLabs/aya-expanse-8b is gated=auto; ungated mirror matches all 4 shards."),
    # large (Colab)
    dict(slug="gemma-4-31b", plan_name="Gemma 4 31B", role="large", family="Gemma",
         repo="google/gemma-4-31B", bos=2,
         bos_source="text_config bos_token_id=2; tokenizer '<bos>' id 2"),
    dict(slug="muse-glimmer-1.5-30b", plan_name="Muse Glimmer 1.5 30B", role="large", family="Meta Muse",
         repo="meta-models/Muse-Glimmer-1.5-30B", bos=200000,
         bos_source="text_config bos_token_id=200000; tokenizer '<|begin_of_text|>' id 200000",
         base_weights_available=False, weights_variant="single release (no separate base repo found)",
         note="Single public release; model card describes an agentic/coding model."),
    dict(slug="alia-40b", plan_name="ALIA-40b", role="large", family="BSC ALIA",
         repo="BSC-LT/ALIA-40b", bos=1,
         bos_source="config bos_token_id=1; tokenizer '<s>' id 1"),
    dict(slug="eurollm-22b", plan_name="EuroLLM-22B", role="large", family="EuroLLM",
         repo="utter-project/EuroLLM-22B-Preview", bos=1,
         bos_source="config bos_token_id=1; tokenizer '<s>' id 1",
         note="Latest utter-project/EuroLLM-22B-2512 is gated=auto with no matching ungated mirror (owner line); "
              "the ungated official base Preview release (single pytorch_model.bin) is the available base weights."),
    dict(slug="qwen2.5-72b", plan_name="Qwen2.5-72B", role="large", family="Qwen",
         repo="Qwen/Qwen2.5-72B", bos=151643,
         bos_source="config bos_token_id=151643; tokenizer bos_token=null (same policy as E13 qwen group)"),
    dict(slug="llama-3.3-70b", plan_name="Llama-3.3-70B", role="large", family="Llama",
         repo="unsloth/Llama-3.3-70B-Instruct", official_repo="meta-llama/Llama-3.3-70B-Instruct",
         official_gated=True, bos=128000,
         bos_source="config bos_token_id=128000; tokenizer '<|begin_of_text|>' id 128000",
         base_weights_available=False, weights_variant="instruct (no base 3.3-70B release found)",
         note="Official meta-llama/Llama-3.3-70B-Instruct is gated=manual; ungated unsloth mirror matches all 30 shards."),
    dict(slug="mistral-small-3.2-24b", plan_name="Mistral Small 3.2 24B", role="large", family="Mistral",
         repo="mistralai/Mistral-Small-3.2-24B-Instruct-2506", bos=1,
         bos_source="tekken.json special token '<s>' rank 1; tokenizer_config.json absent",
         base_weights_available=False, weights_variant="instruct (no 3.2 base release)",
         ignore_safetensors=["consolidated.safetensors"],
         note="No tokenizer_config.json/tokenizer.json in the repo; tekken.json is the tokenizer file."),
    # large descriptive (MoE / hybrid)
    dict(slug="gemma-4-26b-a4b", plan_name="Gemma 4 26B-A4B (MoE)", role="large_descriptive", family="Gemma",
         repo="google/gemma-4-26B-A4B", bos=2,
         bos_source="text_config bos_token_id=2; tokenizer '<bos>' id 2", descriptive_only=True,
         note="MoE (128 experts, top-8), descriptive only."),
    dict(slug="qwen3.8-27b", plan_name="Qwen3.8-27B (hybrid attention)", role="large_descriptive", family="Qwen",
         repo="Qwen/Qwen3.8-27B", bos=None,
         bos_source="tokenizer_config bos_token=null; Qwen3 policy no BOS (V1 --bos -1)",
         base_weights_available=False, weights_variant="post-trained release (only public weights)",
         descriptive_only=True,
         note="Hybrid attention: 48 linear-attention layers + 16 full-attention layers (full every 4th); "
              "descriptive only. Post-trained/multimodal release."),
]


# Extra batch prepared on 22.12 under PLAN_ZOO amendment Z-A1 for the 26.12 run: model cards declare an
# incomplete subset of the eight ZOO languages.  Kept separate from the pre-registered 26-model ZOO registry.
EXTRA_SPECS = [
    dict(slug="granite-3.3-2b", plan_name="Granite 3.3 2B", role="extra26", family="IBM Granite",
         repo="ibm-granite/granite-3.3-2b-base", bos=None,
         bos_source="tokenizer_config bos_token '<|endoftext|>' id 0, add_bos_token unset; same Granite rule as "
                    "Granite-3.3-8B: no BOS (pre-data probe: BOS=0 poisons PPL; V1 --bos -1)"),
    dict(slug="phi-4-mini", plan_name="Phi-4-mini", role="extra26", family="Microsoft Phi",
         repo="microsoft/Phi-4-mini-instruct", bos=199999,
         bos_source="config bos_token_id=199999; tokenizer '<|endoftext|>' id 199999 (add_bos_token=false)",
         base_weights_available=False, weights_variant="instruct (no base release found on HF)",
         note="Instruct release only; Phi3ForCausalLM with longrope and partial_rotary_factor=0.75."),
    dict(slug="aya-expanse-8b", plan_name="Aya-Expanse-8B", role="extra26", family="Cohere Aya",
         repo="adamo1139/aya-expanse-8b-ungated", official_repo="CohereLabs/aya-expanse-8b",
         official_gated=True, bos=5,
         bos_source="config bos_token_id=5; tokenizer '<BOS_TOKEN>' id 5 (add_bos_token=true)",
         base_weights_available=False, weights_variant="post-trained/chat release (only public weights)",
         note="Official CohereLabs/aya-expanse-8b is gated=auto; ungated mirror matches all 4 shards."),
    dict(slug="teuken-7b", plan_name="Teuken-7B", role="extra26", family="openGPT-X Teuken",
         repo="openGPT-X/Teuken-7B-base-v0.6", bos=1,
         bos_source="config bos_token_id=1; tokenizer SPTokenizer (tokenizer.model) id 1; SentencePiece NFKC",
         note="Tokenizer ships tokenizer.model + gptx_tokenizer.py only (no tokenizer.json); NFKC normalization."),
    dict(slug="falcon-h1-7b", plan_name="Falcon-H1-7B", role="extra26", family="TII Falcon",
         repo="tiiuae/Falcon-H1-7B-Base", bos=1,
         bos_source="config bos_token_id=1; tokenizer id 1 ('>>ABSTRACT<<'; tokenizer_config bos_token=null)",
         note="Hybrid attention + Mamba2 (44 layers, 12 heads, 2 KV heads, head_dim 128)."),
    dict(slug="mistral-nemo-12b", plan_name="Mistral-Nemo-12B", role="extra26", family="Mistral",
         repo="mistralai/Mistral-Nemo-Base-2407", bos=1,
         bos_source="config bos_token_id=1; tokenizer '<s>' id 1 (add_bos_token=true)",
         ignore_safetensors=["consolidated.safetensors"],
         note="Base weights; consolidated.safetensors duplicates the 5 shards and is ignored."),
]


def api_model(repo: str) -> dict:
    r = requests.get(f"{API}/{repo}", params={"blobs": True}, timeout=60)
    r.raise_for_status()
    return r.json()


def raw_file(repo: str, rev: str, name: str) -> bytes | None:
    u = f"https://huggingface.co/{repo}/resolve/{rev}/{urllib.parse.quote(name)}"
    r = requests.get(u, timeout=120)
    return r.content if r.status_code == 200 else None


def shard_map(j: dict, ignore: list[str]) -> dict[str, dict]:
    out = {}
    for s in j.get("siblings", []):
        fn = s.get("rfilename", "")
        if fn in ignore:
            continue
        if not fn.endswith((".safetensors", ".bin")):
            continue
        size = s.get("size")
        sha = (s.get("lfs") or {}).get("sha256")
        if fn.endswith(".bin") and sha is None:
            continue  # auxiliary files; weight bins have LFS metadata
        if fn.endswith(".safetensors") or fn == "pytorch_model.bin":
            out[fn] = dict(bytes=size, sha256=sha,
                           format="safetensors" if fn.endswith(".safetensors") else "pytorch_bin")
    return out


def safetensors_header(repo: str, rev: str, fn: str) -> dict:
    u = f"https://huggingface.co/{repo}/resolve/{rev}/{urllib.parse.quote(fn)}"
    h = requests.get(u, headers={"Range": "bytes=0-7"}, timeout=60)
    h.raise_for_status()
    n = struct.unpack("<Q", h.content)[0]
    hdr = requests.get(u, headers={"Range": f"bytes=8-{8 + n - 1}"}, timeout=120)
    hdr.raise_for_status()
    return json.loads(hdr.content)


def tensor_names(repo: str, rev: str, shards: dict[str, dict]) -> list[str]:
    st = sorted(k for k, v in shards.items() if v["format"] == "safetensors")
    if not st:
        return []
    idx_name = "model.safetensors.index.json"
    idx = raw_file(repo, rev, idx_name)
    if idx:
        wm = json.loads(idx).get("weight_map", {})
        if wm:
            return sorted(wm)
    fn = next((x for x in st if x == "model.safetensors"), st[0])
    return sorted(k for k in safetensors_header(repo, rev, fn) if k != "__metadata__")


def lm_head_rows(repo: str, rev: str, shards: dict[str, dict]) -> int | None:
    st = sorted(k for k, v in shards.items() if v["format"] == "safetensors")
    if not st:
        return None
    idx = raw_file(repo, rev, "model.safetensors.index.json")
    priority = ["lm_head.weight", "output.weight", "model.embed_tokens.weight",
                "model.language_model.embed_tokens.weight", "transformer.output_layer.weight",
                "language_model.lm_head.weight", "transformer.embedding.word_embeddings.weight"]
    if idx:
        wm = json.loads(idx).get("weight_map", {})
        target = None
        for k in priority:
            if k in wm:
                target = (wm[k], k)
                break
        if target is None:
            for k in sorted(wm):
                if any(x in k for x in ("lm_head", "output_layer", "embed_tokens", "word_embeddings")):
                    target = (wm[k], k)
                    break
        if target is None:
            return None
        hdr = safetensors_header(repo, rev, target[0])
        sh = hdr.get(target[1], {}).get("shape")
        return int(sh[0]) if sh else None
    for fn in st:
        hdr = safetensors_header(repo, rev, fn)
        for k in priority:
            if k in hdr and k != "__metadata__":
                return int(hdr[k]["shape"][0])
        for k, v in hdr.items():
            if k != "__metadata__" and any(x in k for x in ("lm_head", "output_layer", "embed_tokens", "word_embeddings")):
                return int(v["shape"][0])
    return None


def llama_support(llama_dir: pathlib.Path, hf_arch: str) -> dict:
    """Check TEXT_MODEL_MAP + registered converter class + llama-arch.cpp names at the pinned source tree."""
    conv_py = (llama_dir / "conversion" / "__init__.py").read_text(encoding="utf-8")
    m = re.search(rf'"{re.escape(hf_arch)}"\s*:\s*"([^"]+)"', conv_py)
    group = m.group(1) if m else None
    arch_basenames = set(re.findall(r'\{\s*LLM_ARCH_[A-Z0-9_]+,\s*"([^"]+)"\s*\}',
                                   (llama_dir / "src" / "llama-arch.cpp").read_text(encoding="utf-8")))
    if group is None:
        return dict(supported=False, conversion_group=None, llama_arch=None, reason="no TEXT_MODEL_MAP entry")
    # Run the converter's own registry in a subprocess-free way: the module only needs torch/gguf from the source tree.
    old_path = list(sys.path)
    cls = None
    try:
        sys.path.insert(0, str(llama_dir))
        sys.path.insert(0, str(llama_dir / "gguf-py"))
        import importlib
        conv = importlib.import_module("conversion")
        conv.load_all_models()
        cls = conv.ModelBase._model_classes[conv.ModelType.TEXT].get(hf_arch)
        arch = None
        if cls is not None:
            for k in cls.__mro__:
                if "model_arch" in k.__dict__:
                    arch = getattr(k.__dict__["model_arch"], "name", None)
                    break
    except Exception as e:  # noqa: BLE001
        arch = None
        err = repr(e)
    else:
        err = None
    finally:
        sys.path[:] = old_path
    # MODEL_ARCH enum names use underscores, llama-arch.cpp names use hyphens/lowercase; e.g. COMMAND_R -> command-r
    norm_arch = arch.lower().replace("_", "-") if arch else None
    supported = bool(norm_arch is not None and norm_arch in {x.lower() for x in arch_basenames})
    return dict(supported=supported, conversion_group=group, converter_class=cls.__name__ if cls else None,
                llama_arch=norm_arch, reason=err)


def summarize_tensors(names: list[str]) -> str:
    return hashlib.sha256("\n".join(names).encode()).hexdigest() if names else None


def text_section(cfg: dict) -> dict:
    if isinstance(cfg.get("text_config"), dict):
        return cfg["text_config"]
    return cfg


def record_from_config(cfg: dict) -> dict:
    tc = text_section(cfg)
    mt = tc.get("model_type") or cfg.get("model_type")
    heads = tc.get("num_attention_heads") or tc.get("n_head")
    n_layer = tc.get("num_hidden_layers") or tc.get("num_layers") or tc.get("n_layer")
    n_kv = tc.get("num_key_value_heads")
    if n_kv is None and tc.get("multi_query_group_num") is not None:
        n_kv = tc.get("multi_query_group_num") if tc.get("multi_query_attention", True) else heads
    if n_kv is None:
        n_kv = heads
    head_dim = tc.get("head_dim") or tc.get("kv_channels")
    if head_dim is None and heads and tc.get("hidden_size"):
        head_dim = tc["hidden_size"] // heads
    layer_types = tc.get("layer_types")
    head_dim_global = tc.get("global_head_dim")
    n_kv_global = tc.get("num_global_key_value_heads")
    # per-layer KV element count (K only; multiply by 2 for K+V)
    if layer_types and head_dim_global and n_kv_global:
        n_full = sum(1 for x in layer_types if x == "full_attention")
        n_other = len(layer_types) - n_full
        kv_elems = n_other * n_kv * head_dim + n_full * n_kv_global * head_dim_global
        head_dims = sorted({head_dim, head_dim_global})
        kv_heads_by_type = {"swa_or_other": n_kv, "full": n_kv_global}
    elif layer_types and "linear_attention" in layer_types:
        n_full = sum(1 for x in layer_types if x == "full_attention")
        kv_elems = n_full * n_kv * head_dim
        head_dims = sorted({head_dim})
        kv_heads_by_type = {"full": n_kv, "linear_attention": 0}
    else:
        kv_elems = int(n_layer) * int(n_kv) * int(head_dim)
        head_dims = [head_dim]
        kv_heads_by_type = {"all": n_kv}
    return dict(
        model_type=mt, architectures=cfg.get("architectures"),
        n_layer=int(n_layer) if n_layer is not None else None,
        n_kv_head=int(n_kv) if n_kv is not None else None,
        head_dim=int(head_dim) if head_dim is not None else None,
        head_dim_global=int(head_dim_global) if head_dim_global is not None else None,
        n_kv_head_global=int(n_kv_global) if n_kv_global is not None else None,
        n_layer_with_kv=int(sum(1 for x in layer_types if x == "full_attention")) if layer_types and "linear_attention" in layer_types else (int(n_layer) if n_layer is not None else None),
        head_dims=[int(x) for x in head_dims], kv_heads_by_type=kv_heads_by_type,
        kv_elems_per_token=int(kv_elems),
        kv_bytes_per_token_f16=int(kv_elems * 2 * 2),  # K and V, f16
        vocab_size=tc.get("vocab_size"),
        max_position_embeddings=tc.get("max_position_embeddings"),
        attention_bias_config=tc.get("attention_bias", tc.get("add_qkv_bias")),
        qk_norm_config=tc.get("qk_norm", tc.get("use_qk_norm")),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llama-dir", default=str(pathlib.Path.home() / "tenzo-refs" / "llama.cpp"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--set", choices=("zoo", "extra26"), default="zoo")
    a = ap.parse_args()
    llama = pathlib.Path(a.llama_dir)
    assert llama.is_dir(), llama
    specs = EXTRA_SPECS if a.set == "extra26" else SPECS
    if a.out is None:
        a.out = str(OUT if a.set == "zoo" else OUT.parent / "extra26" / "models.json")
    out_models = {}
    owner_items = []

    for sp in specs:
        repo = sp["repo"]
        j_sel = api_model(repo)
        rev = j_sel["sha"]
        shards = shard_map(j_sel, sp.get("ignore_safetensors", []))
        rec = dict(
            slug=sp["slug"], plan_name=sp["plan_name"], role=sp["role"],
            plan_order=sp.get("reserve_order") if sp["role"] == "reserve" else None,
            family=sp["family"], hf_repo=repo, hf_revision=rev,
            official_hf_repo=sp.get("official_repo", repo),
            official_gated=bool(sp.get("official_gated", j_sel.get("gated"))),
            selected_gated=bool(j_sel.get("gated")),
            mirror_used=("official_repo" in sp),
            mirror_alt=sp.get("mirror_alt", []),
            mirror_verified=None,
            license=(sorted(t for t in j_sel.get("tags", []) if t.startswith("license:")) or ["not_declared_in_hf_tags"]),
            base_weights_available=sp.get("base_weights_available", True),
            weights_variant=sp.get("weights_variant", "base"),
            fallback_to_instruct=(not sp.get("base_weights_available", True)),
            descriptive_only=bool(sp.get("descriptive_only", False)),
            run_on="colab" if sp["role"].startswith("large") else "kaggle_t4",
            active=sp["role"] in ("base", "targeted"),
            bos=sp["bos"], bos_source=sp["bos_source"], note=sp.get("note"),
            shards=shards,
            expected_safetensors_sha256={k: v["sha256"] for k, v in shards.items() if v["format"] == "safetensors"},
            ignored_duplicate_files=sp.get("ignore_safetensors", []),
            safetensors_params=(j_sel.get("safetensors") or {}).get("total"),
            weight_format=sorted({v["format"] for v in shards.values()}),
        )
        if "official_repo" in sp:
            j_off = api_model(sp["official_repo"])
            off_shards = shard_map(j_off, sp.get("ignore_safetensors", []))
            same = set(shards) == set(off_shards) and all(
                shards[k]["sha256"] == off_shards[k]["sha256"] for k in shards
            ) and bool(shards)
            rec["mirror_verified"] = bool(same)
            rec["official_hf_revision"] = j_off["sha"]
            rec["official_shards"] = off_shards
            if not same:
                rec["active"] = False
                rec["excluded_reason"] = "gated official repository and mirror shards do not match"
                owner_items.append(dict(model=sp["plan_name"], repo=sp["official_repo"],
                                        reason="gated and no verified mirror"))
        elif rec["official_gated"]:
            rec["active"] = False
            rec["excluded_reason"] = "gated repository without mirror"
            owner_items.append(dict(model=sp["plan_name"], repo=repo, reason="gated and no verified mirror"))

        cfg_b = raw_file(repo, rev, "config.json")
        assert cfg_b is not None, f"config.json missing for {repo}@{rev}"
        cfg = json.loads(cfg_b)
        cs = record_from_config(cfg)
        rec.update(cs)
        rec["config_sha256"] = hashlib.sha256(cfg_b).hexdigest()
        rec["head_dim_multiple_of_64"] = bool(cs["head_dims"]) and all(d % 64 == 0 for d in cs["head_dims"])
        # rotation in llama.cpp 7b923e6 requires a positive uniform n_embd_head_k_all across KV layers (see
        # llama-kv-cache.cpp: if layer head dims differ, n_embd_head_k_all = -1 and rotation is never enabled).
        if not rec["head_dim_multiple_of_64"]:
            rec["rotation_supported"] = False
            rec["rotation_note"] = "head_dim is not a multiple of 64: llama.cpp rotation is not enabled"
        else:
            rec["rotation_supported"] = True
            if len(cs["head_dims"]) > 1:
                rec["rotation_note"] = (
                    f"all layer head_dims {cs['head_dims']} are multiples of 64; llama.cpp instantiates separate "
                    "KV caches per head width (observed n_rot_k 256 and 512, n_rot_v 64 for Gemma 4)")
            elif cs["kv_heads_by_type"].get("linear_attention") == 0:
                rec["rotation_note"] = "head_dim multiple of 64; linear-attention layers have no KV cache"
            else:
                rec["rotation_note"] = "head_dim multiple of 64"

        # architecture support in pinned llama.cpp
        hf_arch = (cfg.get("architectures") or [None])[0]
        rec["hf_architectures"] = cfg.get("architectures")
        rec["hf_architecture"] = hf_arch
        sup = llama_support(llama, hf_arch)
        rec["llama_cpp_pin"] = PIN
        rec["llama_arch"] = sup["llama_arch"]
        rec["conversion_group"] = sup["conversion_group"]
        rec["converter_class"] = sup["converter_class"]
        rec["supported_in_pin"] = sup["supported"]
        if not sup["supported"]:
            rec["active"] = False
            rec["excluded_reason"] = "architecture not supported in llama.cpp pin 7b923e6"
            owner_items.append(dict(model=sp["plan_name"], repo=repo,
                                    reason="architecture not supported in pin"))

        # QKV bias / QK-norm from tensor names (text tower only; vision/audio towers ignored)
        names = tensor_names(repo, rev, shards)
        rec["tensor_names_sha256"] = summarize_tensors(names)
        text_names = [n for n in names if not any(x in n for x in ("vision", "visual", "audio", "image_encoder"))
                      and not n.startswith("mtp.")]
        bias_hits = sorted(n for n in text_names if n.endswith(".bias") and re.search(
            r"(qkv|q_proj|k_proj|v_proj|query_key_value|wq|wk|wv|attention\.query|attention\.key|attention\.value)", n))
        qk_hits = sorted(n for n in text_names if re.search(r"(q_norm|k_norm|query_layernorm|key_layernorm)(\.weight)?$", n))
        rec["tensor_evidence"] = dict(qkv_bias_examples=bias_hits[:4], qk_norm_examples=qk_hits[:4])
        rec["qkv_bias"] = bool(bias_hits) if names else bool(cs.get("attention_bias_config") or False)
        rec["qk_norm"] = bool(qk_hits) if names else bool(cs.get("qk_norm_config") or False)
        rows = lm_head_rows(repo, rev, shards)
        rec["vocab_rows"] = rows if rows is not None else cs.get("vocab_size")
        rec["vocab_rows_source"] = "output/lm_head/embedding tensor shape" if rows is not None else "config vocab_size"
        if not names:
            rec["tensor_note"] = "no safetensors tensors (pytorch_model.bin); bias/QK-norm inferred from config/architecture"
        out_models[sp["slug"]] = rec

    # Latest gated EuroLLM-22B release: line for the owner (not selected).
    if a.set == "zoo":
        try:
            j22 = api_model("utter-project/EuroLLM-22B-2512")
            owner_items.append(dict(
                model="EuroLLM-22B (2512 release)", repo="utter-project/EuroLLM-22B-2512",
                revision=j22.get("sha"), gated=j22.get("gated"),
                reason="gated=auto; no ungated safetensors mirror found; registry uses ungated official "
                       "utter-project/EuroLLM-22B-Preview for the large slot"))
        except Exception as e:  # noqa: BLE001
            owner_items.append(dict(model="EuroLLM-22B (2512 release)", repo="utter-project/EuroLLM-22B-2512",
                                    reason=f"metadata query failed: {e!r}"))

    out = dict(
        plan=("results/2026-12-22_zoo/extra26/PLAN_EXTRA26.md" if a.set == "extra26"
              else "results/2026-12-22_zoo/PLAN_ZOO.md"),
        created=("2026-12-22" if a.set == "extra26" else "2026-12-21"),
        llama_cpp_pin=PIN, registry_method=(
            "Public HF API ?blobs=true for revision/shards/license/gated; config.json and tensor names for "
            "layers/KV heads/head_dim/QKV bias/QK-norm; TEXT_MODEL_MAP + conversion registry + llama-arch.cpp "
            "for architecture support in the pin; gated repos only through mirrors whose every safetensors "
            "shard SHA-256 equals the official LFS digest."),
        rotation_rule=(
            "llama.cpp 7b923e6 llama-kv-cache.cpp enables rotation only when n_embd_head_k_all > 0 (uniform across "
            "KV layers) and head dim is a multiple of 64; mixed head dims across layers => n_embd_head_k_all=-1, "
            "rotation never enabled (n_rot_k=n_rot_v=0)."),
        families=sorted({r["family"] for r in out_models.values()}),
        owner_items=owner_items,
        models=out_models,
    )
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {p.relative_to(ROOT)}: {len(out_models)} models, {len(owner_items)} owner items")
    for slug, r in out_models.items():
        print(f"  {slug:24} {r['role']:17} fam={r['family']:17} arch={r['llama_arch']} sup={r['supported_in_pin']} "
              f"L={r['n_layer']} kv={r['n_kv_head']} hd={r['head_dims']} rot={r['rotation_supported']} "
              f"bias={r['qkv_bias']} qkn={r['qk_norm']} bos={r['bos']} gated={r['official_gated']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
