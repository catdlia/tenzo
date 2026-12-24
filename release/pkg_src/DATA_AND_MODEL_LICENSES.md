# Data and Model Licenses

Our own code in this package is licensed under **Apache-2.0** (see `LICENSE`).
Third-party evaluation corpora and pretrained models retain their own upstream licenses listed below.

## Evaluation Corpora

**No corpus text and no token IDs are distributed in this package.** Only per-window numeric sums (token counts, KL sums, NLL sums, window indices, character totals) and aggregated metrics are included.

| Corpus | License | Primary Source |
|---|---|---|
| FLORES-200 | CC BY-SA 4.0 | `github.com/facebookresearch/flores` (`LICENSE_CC-BY-SA`); `huggingface.co/datasets/facebook/flores` |
| NTREX-128 | CC BY-SA 4.0 | `github.com/MicrosoftTranslator/NTREX` (`LICENSE.md`) |
| WMT24++ | Apache-2.0 | `huggingface.co/datasets/google/wmt24pp` (revision `fd7405c06494bc66a57b25f55d217a72f96e60dc`, post-edited target text) |

Citations requested by the corpus authors: NLLB Team (2022) for FLORES-200; Federmann et al. (2022) and Barrault et al. (2019) for NTREX-128.

## Pretrained Models

No model weights are distributed in this package. Model identifiers, Hugging Face commit revisions, and upstream license tags recorded from model cards (checked 2026-12-23 / 2026-12-24):

| Repository | Revision | Params (B) | Type | Role | License |
|---|---|---:|---|---|---|
| `allenai/OLMo-2-0425-1B` | `a1847dff` | 1.48 | base | cache | apache-2.0 |
| `BSC-LT/salamandra-2b` | `f3a6092c` | 2.25 | base | cache, weights | apache-2.0 |
| `HuggingFaceTB/SmolLM3-3B-Base` | `d78a42f7` | 3.08 | base | cache | apache-2.0 |
| `ibm-granite/granite-3.3-2b-base` | `c15dc681` | 2.53 | base | cache, weights | apache-2.0 |
| `microsoft/Phi-4-mini-instruct` | `cfbefacb` | 3.84 | instruct | cache, weights | mit |
| `mistralai/Mistral-7B-v0.1` | `27d67f1b` | 7.24 | base | cache | apache-2.0 |
| `Qwen/Qwen3-1.7B-Base` | `ea980cb0` | 1.72 | base | cache | apache-2.0 |
| `Qwen/Qwen3-14B-Base` | `0b0bd373` | 14.77 | base | cache | apache-2.0 |
| `tiiuae/Falcon3-3B-Base` | `092c29e3` | 3.23 | base | cache, weights | other |
| `TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T` | `59f6f375` | 1.10 | base | cache, weights | apache-2.0 |
| `unsloth/gemma-2-2b-it` | `457f2e15` | 2.61 | instruct | cache, weights | gemma |
| `unsloth/gemma-2-9b-it` | `fc7d4737` | 9.24 | instruct | cache | gemma |
| `unsloth/gemma-3-12b-pt` | `54ba4a26` | 12.19* | base | cache | gemma |
| `unsloth/gemma-3-27b-pt` | `eb493e07` | 27.43* | base | exception (27B) | gemma |
| `unsloth/gemma-3-4b-it` | `bf46152c` | 4.30* | instruct | cache | gemma |
| `unsloth/gemma-3-4b-pt` | `52aba939` | 4.30* | base | cache | gemma |
| `unsloth/Llama-3.2-1B` | `9535bd9b` | 1.24 | base | cache | llama3.2 |
| `unsloth/Llama-3.2-3B` | `d4446454` | 3.21 | base | cache | llama3.2 |
| `unsloth/Meta-Llama-3.1-8B` | `e9a141a2` | 8.03 | base | cache | llama3.1 |
| `utter-project/EuroLLM-1.7B` | `539c08ef` | n/a | base | cache | apache-2.0 |
| `allenai/OLMo-2-1124-13B` | `3fefddc1` | 13.72 | base | cache (large) | apache-2.0 |
| `tiiuae/Falcon3-10B-Base` | `34bb99a8` | 10.31 | base | cache (large) | other |
| `mistralai/Mistral-Nemo-Base-2407` | `a4477a2f` | 12.25 | base | cache (large) | apache-2.0 |
| `microsoft/phi-4` | `2db69c1c` | 14.66 | instruct | cache (large) | mit |
| `speakleash/Bielik-7B-v0.1` | `ac6440af` | 7.24 | base | adapted sibling (PL) | apache-2.0 |
| `LeoLM/leo-mistral-hessianai-7b` | `19122019` | n/a | base | adapted sibling (DE) | apache-2.0 |
| `CYFRAGOVPL/Llama-PLLuM-8B-base-2412` | `5f6d2690` | 8.03 | base | adapted (D2) | llama3.1 |
| `INSAIT-Institute/BgGPT-Gemma-2-2.6B-IT-v1.0` | `ce5ffcc8` | 2.61 | instruct | adapted (D2) | gemma |
| `INSAIT-Institute/BgGPT-Gemma-2-9B-IT-v1.0` | `ce97d725` | 9.24 | instruct | adapted (D2) | gemma |
| `INSAIT-Institute/BgGPT-Gemma-3-4B-IT` | `7a911c47` | 4.30* | instruct | adapted (D2) | gemma |
| `INSAIT-Institute/MamayLM-Gemma-2-9B-IT-v0.1` | `c6f0a6d9` | 9.24 | instruct | adapted (D2) | gemma |
| `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0` | `d412311b` | 4.30* | instruct | adapted (D2) | gemma |
| `OPI-PG/Qra-1b` | `a273489a` | 1.10 | base | adapted (D2) | apache-2.0 |
| `Qwen/Qwen3-0.6B-Base` | `da87bfb6` | 0.60 | base | engine plan only | apache-2.0 |
| `Qwen/Qwen3-4B` | `1cfa9a72` | 4.02 | instruct | engine plan / needle | apache-2.0 |

\* Includes multimodal vision weights that are inactive on text-only evaluation.

### Notes
- Llama and Gemma checkpoints were loaded from `unsloth/` mirrors rather than Meta or Google repositories directly. Weight identity with upstream repositories was not independently hashed here.
- `Falcon3` checkpoints declare license tag `other` on Hugging Face; consult the upstream Falcon license terms before redistributing derived weights.
- `utter-project/EuroLLM-1.7B` is gated on Hugging Face; the recorded revision (`539c08ef`) precedes a later model-card update.
- `CYFRAGOVPL/Llama-PLLuM-8B-base-2412` appears under its earlier short name `pllum-8b` in raw measurement folders.
- `Bielik-7B-v0.1` and `LeoLM/leo-mistral-hessianai-7b` are included in the updated 9-pair/8-pair D2 analysis and third sibling pair (the historical 7-pair/6-pair D2 snapshot is also reproducible via `legacy_ntrex` / `legacy_wmt24pp`).
