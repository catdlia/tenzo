"""E13 registry: models (sets G, S, L), languages, KV types. One source for ids, covariates, KV bytes.

Local copies of tokenizer.json / config.json live outside the repo in ~/tenzo-refs/hf-e13/<repo with / -> __>/ (fetched by
scripts/e13_fetch_configs.py); nothing of the weights is downloaded here.
"""
from __future__ import annotations

import pathlib

HF_DIR = pathlib.Path.home() / "tenzo-refs" / "hf-e13"

MAIN_LANGS = ["eng_Latn", "deu_Latn", "ukr_Cyrl", "bul_Cyrl", "pol_Latn", "ces_Latn", "tur_Latn", "ell_Grek"]
EXT_LANGS = ["fra_Latn", "kaz_Cyrl", "fin_Latn", "kat_Geor", "arb_Arab", "hin_Deva", "zho_Hans"]
ONE_OFF_LANGS = ["jpn_Jpan"]
ALL_LANGS = MAIN_LANGS + EXT_LANGS + ONE_OFF_LANGS

# short lang ids used in file names and CSV `lang`
SHORT = {c: c.split("_")[0] for c in ALL_LANGS}

# bits per element of the ggml types (block bytes * 8 / block size)
KV_BITS = {"f16": 16.0, "q8_0": 8.5, "q5_1": 6.0, "q4_0": 4.5}

# slug -> (hf_repo used for tokenizer/config, set membership, tokenizer group, bos policy)
# bos: integer id prepended to every window, or None = no prefix (window starts with the first text token).
# Policy (amendment A1: "BOS — як у T53"; sources also written to ids_meta.json per variant/model):
#   qwen2.5 151643 = T53 flores_windows_meta.json bos_ids.qwen; eurollm 1 = T53 bos_ids.eurollm;
#   llama3 128000 = survey meta_llama3 (same ids as T53 bitnet); gemma2 2 = realkv meta_gemma-it; gemma3 2 = survey meta_gemma3;
#   olmo2 100257 = survey meta_olmo2 / B-A5; smollm2 0 = H4 flores_smollm2_meta.json.
#   qwen3-*-base: none — survey amendment A2 (tokenizer_config add_bos_token=false on all three, no native bos_token;
#   config bos_token_id=151643 is <|endoftext|> and poisons: HF PPL EN 20.28 -> 50.52). V2-lite on the real GGUF is the
#   arbiter: a failing policy is changed by a new amendment, not silently.
MODELS = {
    # set G (and S, L members)
    "qwen2.5-1.5b": ("Qwen/Qwen2.5-1.5B", "GS", "qwen", 151643),
    "qwen3-1.7b-base": ("Qwen/Qwen3-1.7B-Base", "GS", "qwen", None),
    "llama-3.2-3b": ("unsloth/Llama-3.2-3B", "GS", "llama3", 128000),
    "gemma-3-4b-pt": ("unsloth/gemma-3-4b-pt", "GS", "gemma3", 2),
    "eurollm-1.7b": ("utter-project/EuroLLM-1.7B", "GS", "eurollm", 1),
    "llama-3.1-8b": ("unsloth/Meta-Llama-3.1-8B", "GS", "llama3", 128000),
    # set S only
    "qwen2.5-0.5b": ("Qwen/Qwen2.5-0.5B", "S", "qwen", 151643),
    "qwen2.5-3b": ("Qwen/Qwen2.5-3B", "S", "qwen", 151643),
    "qwen3-0.6b-base": ("Qwen/Qwen3-0.6B-Base", "S", "qwen", None),
    "qwen3-4b-base": ("Qwen/Qwen3-4B-Base", "S", "qwen", None),
    "llama-3.2-1b": ("unsloth/Llama-3.2-1B", "S", "llama3", 128000),
    "gemma-3-1b-pt": ("unsloth/gemma-3-1b-pt", "S", "gemma3", 2),
    "olmo-2-0425-1b": ("allenai/OLMo-2-0425-1B", "S", "olmo2", 100257),
    "smollm2-1.7b": ("HuggingFaceTB/SmolLM2-1.7B", "S", "smollm2", 0),
    # set L (also in S)
    "qwen2.5-14b": ("Qwen/Qwen2.5-14B", "LS", "qwen", 151643),
    "qwen2.5-32b": ("Qwen/Qwen2.5-32B", "LS", "qwen", 151643),
    "gemma-2-27b-it": ("unsloth/gemma-2-27b-it", "LS", "gemma2", 2),
}


def repo_dir(slug: str) -> pathlib.Path:
    return HF_DIR / MODELS[slug][0].replace("/", "__")


def models_in(set_letter: str) -> list[str]:
    return [s for s, v in MODELS.items() if set_letter in v[1]]


# Models measured before E13 (T53 realkv / survey / C5 = Colab realkv_large / ggmlbridge): slug -> (hf repo of the
# architecture, source tag). Architecture comes from the repo's config.json and its safetensors header.
MEASURED_EXTRA = {
    "qwen2.5-7b": ("Qwen/Qwen2.5-7B", "T53;C5"),
    "gemma-2-9b-it": ("unsloth/gemma-2-9b-it", "T53"),
    "mamaylm-gemma-2-9b-it-v0.1": ("INSAIT-Institute/MamayLM-Gemma-2-9B-IT-v0.1", "T53"),
    "bggpt-gemma-2-9b-it-v1.0": ("INSAIT-Institute/BgGPT-Gemma-2-9B-IT-v1.0", "T53"),
    "bggpt-gemma-2-27b-it-v1.0": ("INSAIT-Institute/BgGPT-Gemma-2-27B-IT-v1.0", "C5"),
    "qwen3-8b-base": ("Qwen/Qwen3-8B-Base", "survey"),
    "qwen3-8b-base-nobos": ("Qwen/Qwen3-8B-Base", "survey"),
    "mistral-7b-v0.3": ("mistralai/Mistral-7B-v0.3", "survey"),
    "olmo-2-1124-7b": ("allenai/OLMo-2-1124-7B", "survey"),
    "gemma-3-12b-it": ("unsloth/gemma-3-12b-it", "survey"),
    "mamaylm-gemma-3-12b-it-v1.0": ("INSAIT-Institute/MamayLM-Gemma-3-12B-IT-v1.0", "survey"),
    "lapa-12b-pt": ("lapa-llm/lapa-12b-pt", "survey"),
    "eurollm-9b-instruct": ("adamo1139/EuroLLM-9B-Instruct-ungated", "survey"),
    "spectra-trilm-1.5b": ("SpectraSuite/TriLM_1.5B_Unpacked", "survey"),
    "spectra-floatlm-1.5b": ("SpectraSuite/FloatLM_1.5B", "survey"),
    "spectra-trilm-2.4b": ("SpectraSuite/TriLM_2.4B_Unpacked", "survey"),
    "spectra-floatlm-2.4b": ("SpectraSuite/FloatLM_2.4B", "survey"),
    "bitnet-b1.58-2b": ("microsoft/bitnet-b1.58-2B-4T", "ggmlbridge;survey"),
}
