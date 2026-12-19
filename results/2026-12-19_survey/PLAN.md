# Plan: E12 Real-Engine Cross-Validation Survey (`llama.cpp`)

**Pre-registration commit rule:** This file (`PLAN.md`), `PLAN_E11.md`, and `scripts/analyze_e11.py` are committed BEFORE any E12 scoring run begins. Any subsequent change is appended as a dated `# Amendment A<n>` and committed BEFORE the data it governs.

## 0. Scope & Research Questions

T53 (`results/2026-12-19_realkv/`) evaluated real `llama.cpp` KV-cache types (`f16`, `q8_0`, `q4_0`, `q5_1`) on Gemma-2-9B-IT (+ MamayLM v0.1, BgGPT v1.0) and Qwen2.5 (1.5B, 7B):
- Gemma-2 family: `q4_0/q4_0` caused ≤ 0.3% NLL loss on both EN and UK/BG;
- Qwen2.5 (1.5B, 7B): **K** in `q4_0` caused catastrophic NLL collapse (+139–240%), while **V** in `q4_0` cost ≈ 0–0.7%.

E12 cross-validates the full architecture × weight-quantization × KV-quantization × language grid in real `llama.cpp`:
1. Whether architectures with **QK-norm and no QKV bias** (`Qwen3-8B-Base`, `OLMo-2-1124-7B`, `Gemma-3-12B-IT`, `MamayLM-Gemma-3-12B-IT-v1.0`, `Lapa v0.1.2-instruct`) and **no QKV bias, no QK-norm** (`Llama-3.1-8B`, `Mistral-7B-v0.3`, `EuroLLM-9B-Instruct`) avoid the `q4_0` K-cache collapse;
2. Whether any non-negligible KV degradation (`rel_EN >= 1%`) reproduces the positive cross-linguistic disparity `R = rel_UK - rel_EN > 0`;
3. How weight quantization (`F16`, `Q8_0`, `Q4_K_M`, `Q3_K_M`) interacts with KV quantization (`R(Q4_K_M, q4_0/q4_0)` vs `R(Q8_0, q4_0/q4_0)`, plus descriptive additivity vs super-additivity);
4. Whether the disparity persists across 6 typologically/orthographically distinct languages on `flores11` (`en, uk, bg, pl, cs, de`);
5. Real-engine ternary-weight comparison (`SpectraSuite/TriLM_{1.5B,2.4B}_Unpacked` in `TQ2_0` and `Q8_0` vs `SpectraSuite/FloatLM_{1.5B,2.4B}` in `Q8_0`, real-engine companion to E8).

Only teacher-forced next-token NLL on parallel FLORES windows is measured. Nothing is claimed about downstream tasks or causal mechanism (bias → K outliers → collapse is tested separately in E6).

## 1. Engine, Binaries & Tools

- **Engine:** `ggml-org/llama.cpp`, release tag `v1.2.0`, commit `7b923e60af99239b876f33c192b736623ab573cf`.
- **CUDA binaries:** Reused from T53's Kaggle build output `catdlia/tenzo-realkv-build` (`sm_75`, `-DGGML_CUDA=ON -DGGML_CUDA_FA_QUANTS=f16-f16,q8_0-q8_0,q4_0-q4_0,q4_0-f16,f16-q4_0,q4_0-q8_0,q8_0-q4_0,q5_1-q5_1 -DGGML_CUDA_NO_VMM=ON`).
- **Scorer (`tools/llamacpp_score/llamacpp_score_survey.cpp`):** Rebuilt from source in every Kaggle kernel against the shipped `libllama.so`/`libggml.so` (leaving T53's `llamacpp_score.cpp` untouched). Identical scoring semantics (flash attention explicitly `ENABLED`, `n_ctx` rounded up to multiple of 256, `n_batch = n_ubatch = n_ctx`, double-precision log-softmax over full `n_vocab`), plus `--split-mode none|layer|row` (default `layer`) and multi-GPU `kvdev` logging.
- **Quantizer (`tools/llamacpp_score/llamacpp_quant_survey.cpp`):** Calls `llama_model_quantize()` from the pinned `libllama.so` to quantize a single F16-GGUF per model into `Q8_0`, `Q4_K_M`, `Q3_K_M`, `TQ2_0`, or `TQ1_0` (`max_buf_size = 2 GiB`).
- **Spectra `TQ2_0` backend note:** `ggml-cuda` in `llama.cpp v1.2.0` (`ggml-cuda.cu`) does not implement `GGML_TYPE_TQ2_0` / `TQ1_0` `MUL_MAT` kernels. Therefore `TQ2_0` (and paired CPU `Q8_0` TriLM & FloatLM runs) run on a Kaggle CPU kernel (`--backend cpu --n-gpu-layers 0 --threads 4`, 0 GPU quota), while CUDA `Q8_0`/`Q4_K_M`/`F16`/`Q3_K_M` Spectra runs run on T4 GPU. CPU and CUDA numbers are never mixed inside a paired comparison.

## 2. Verified Model Registry & Mirrors

HF tokens are never used on Kaggle (`hf_secret=False`). Gated official repos are accessed via non-gated community mirrors ONLY after verifying that ALL `.safetensors` shard LFS `sha256` digests in `https://huggingface.co/api/models/<repo>?blobs=true` match the official repository 100% (re-verified at Kaggle download time).

| Prio | Slug | HF Source Repo | Official / Mirror Status & LFS Verification | License | Layers / Q / KV / head_dim (`KV_ELEMS`) | `vocab_rows` | `bos` | LM QKV Bias | QK-Norm | Tok Group |
|---:|---|---|---|---|---|---|---:|---|---|---|
| 1 | `qwen3-8b-base` | `Qwen/Qwen3-8B-Base` | Direct, ungated (`49e3418fbbbc`) | Apache-2.0 | 36 / 32 / 8 / 128 (`36864`) | 151936 | 151643 | No | **Yes** | `qwen3` |
| 2 | `llama-3.1-8b` | `unsloth/Meta-Llama-3.1-8B` | Mirror of gated `meta-llama/Llama-3.1-8B` (`d04e592bb4f6`), **4/4 shards sha256 match** | Llama-3.1 | 32 / 32 / 8 / 128 (`32768`) | 128256 | 128000 | No | No | `llama3` |
| 3 | `mistral-7b-v0.3` | `mistralai/Mistral-7B-v0.3` | Direct, ungated (`caa1feb0e54d`); `consolidated.safetensors` excluded | Apache-2.0 | 32 / 32 / 8 / 128 (`32768`) | 32768 | 1 | No | No | `mistral3` |
| 4 | `olmo-2-1124-7b` | `allenai/OLMo-2-1124-7B` | Direct, ungated (`7df9a82518af`); fp32 shards (29.2 GB) | Apache-2.0 | 32 / 32 / 32 / 128 (`131072`) | 100352 | 100257 | No | **Yes** | `olmo2` |
| 5 | `gemma-3-12b-it` | `unsloth/gemma-3-12b-it` | Mirror of gated `google/gemma-3-12b-it` (`96b6f1eccf38`), **5/5 shards sha256 match** | Gemma | 48 / 16 / 8 / 256 (`98304`) | 262208 | 2 | No (vision-only bias ignored) | **Yes** | `gemma3` |
| 6 | `mamaylm-gemma-3-12b-it-v1.0` | `INSAIT-Institute/MamayLM-Gemma-3-12B-IT-v1.0` | Direct, ungated (`2d4fd7a65bef`) | Gemma | 48 / 16 / 8 / 256 (`98304`) | 262208 | 2 | No | **Yes** | `gemma3` |
| 7 | `lapa-v0.1.2-instruct` | `lapa-llm/lapa-v0.1.2-instruct` | Direct, ungated (`10116908ee51`) | Gemma | 48 / 16 / 8 / 256 (`98304`) | 262208 | 2 | No | **Yes** | `lapa` |
| 8 | `eurollm-9b-instruct` | `adamo1139/EuroLLM-9B-Instruct-ungated` | Mirror of gated `utter-project/EuroLLM-9B-Instruct` (`184b22a2fcf3`), **4/4 shards sha256 match** (budget permitting) | Apache-2.0 | 42 / 32 / 8 / 128 (`43008`) | 128000 | 1 | No | No | `eurollm9` |
| 9a | `spectra-trilm-1.5b` | `SpectraSuite/TriLM_1.5B_Unpacked` | Direct, ungated (`444d5b303d78`) | Apache-2.0 | 24 / 32 / 32 / 64 (`49152`) | 50432 | 0 | No | No | `spectra` |
| 9b | `spectra-floatlm-1.5b` | `SpectraSuite/FloatLM_1.5B` | Direct, ungated (`54b6956ab3c2`) | Apache-2.0 | 24 / 32 / 32 / 64 (`49152`) | 50432 | 0 | No | No | `spectra` |
| 9c | `spectra-trilm-2.4b` | `SpectraSuite/TriLM_2.4B_Unpacked` | Direct, ungated (`f7f052385550`) | Apache-2.0 | 30 / 36 / 36 / 64 (`69120`) | 50304 | 0 | No | No | `spectra` |
| 9d | `spectra-floatlm-2.4b` | `SpectraSuite/FloatLM_2.4B` | Direct, ungated (`6107a85d9bc1`) | Apache-2.0 | 30 / 36 / 36 / 64 (`69120`) | 50304 | 0 | No | No | `spectra` |

**Excluded model record:** `utter-project/EuroLLM-9B` (base) is `gated=auto` and has no matching ungated safetensors mirror on HF Hub, so it is excluded; `utter-project/EuroLLM-9B-Instruct` has an exact 4/4 LFS sha256 mirror (`adamo1139/EuroLLM-9B-Instruct-ungated`) and serves as priority 8 if GPU budget allows.

**Pinned mirror LFS SHA-256 digests:**
- `meta-llama/Llama-3.1-8B` == `unsloth/Meta-Llama-3.1-8B`:
  - `model-00001-of-00004.safetensors`: `f8b9704ab09cdeb097aa4a0a24bca96f906eec36bad63ab495bc21475058601b`
  - `model-00002-of-00004.safetensors`: `c28b25e7541751056ee126627e007f8d4288319733285e9f7b17b9ff6eb313f0`
  - `model-00003-of-00004.safetensors`: `d8e9504dd4e4a146d484c52a97584ec14dac92237c46b064934af67a85e7d383`
  - `model-00004-of-00004.safetensors`: `e4486f35c040f683f7d790354f66c169c109eb9fa0954a4a35d7c458a108405d`
- `google/gemma-3-12b-it` == `unsloth/gemma-3-12b-it`:
  - `model-00001-of-00005.safetensors`: `4847447e92599833e8dbaa3067cd201c3bb5c052efa91f11ba891e43234f7832`
  - `model-00002-of-00005.safetensors`: `891bd54eed03cba9ee1e705533a02a8217fcc29f356e4a1f53e5fd0d178883ad`
  - `model-00003-of-00005.safetensors`: `7cee411d9d57324e50ce064a192cc5a858276d508611b12fc599e0c9767112e0`
  - `model-00004-of-00005.safetensors`: `8bc75a29a730c9e743cad013feda3b0991a913fafe787c58a1c6e20afad97723`
  - `model-00005-of-00005.safetensors`: `ed14bd4908c98fed9f61e8cd410167e0846de9abd78e0452ab092072e5d9252d`
- `utter-project/EuroLLM-9B-Instruct` == `adamo1139/EuroLLM-9B-Instruct-ungated`:
  - `model-00001-of-00004.safetensors`: `645d76c91894206d0b72bc852689fae9b3d7f4def2396399d6bda93a779a631b`
  - `model-00002-of-00004.safetensors`: `742829398a42b9c4ab020a7c226b0cb8868b553c09e64c1bcd8440789170514d`
  - `model-00003-of-00004.safetensors`: `1d31dcab00321b2897ff7ef4ad3f90f70e01f1520d92635e0d1635f27b7682c5`
  - `model-00004-of-00004.safetensors`: `944a65be49a2e4f7d9d1f8add3307283034c07864e1d199ac858d852623e8a64`

**Tokenizer observations:**
- `MamayLM-Gemma-3-12B-IT-v1.0` `tokenizer.json` has the exact same SHA-256 (`4667f2089529...`) as `unsloth/gemma-3-12b-it` (`gemma3` group, EN=5891, UK=9665, `phi_UK=1.641`).
- `lapa-v0.1.2-instruct` has an adapted Ukrainian tokenizer (`lapa` group, EN=5891 identical to `gemma3`, UK=6196 = 1.560× fewer UK tokens, `phi_UK=1.052`).
- All 4 Spectra models share identical `tokenizer.json` (`spectra` group, `bos=0`).

## 3. Data & Grid

- **FLORES-32 EN/UK:** 32 parallel documents (`tenzo.kv.data.encode_parallel_windows`, texts verified against `flores_windows_meta.json`, no truncation).
- **`flores11` (H2, 48 windows):** EN + `uk, bg, pl, cs, de`, built with `scripts/survey_make_ids.py`, no truncation (`max_scored <= 813`, strictly below every model's context length).
- **Phase (a) Core:** FLORES-32 EN/UK; weights `Q8_0` and `Q4_K_M` (both quantized from a single F16-GGUF conversion per model); KV configs `f16/f16`, `q8_0/q8_0`, `q4_0/q4_0`, `q4_0/f16`, `f16/q4_0`, `q4_0/q8_0`, `q8_0/q4_0`, plus `q5_1/q5_1` descriptive.
- **Phase (в) Language dimension:** `flores11` EN + `uk, bg, pl, cs, de`; weights `Q8_0`; KV configs `f16/f16`, `q8_0/q8_0`, `q4_0/q4_0`, `q8_0/q4_0`.
- **Phase (б) Edge weights:** FLORES-32 EN/UK; weights `F16` (`split_mode = layer` on 2×T4; attempted on 12B — OOM recorded cleanly without context truncation) and `Q3_K_M`; KV configs `f16/f16`, `q8_0/q8_0`, `q4_0/q4_0`, `q8_0/q4_0`.
- **Execution order:** (a) all priority models → (в) → (б). Hard Kaggle GPU cap: ≤ 15 GPU-hours total across E12.
- **12B VRAM fallback:** Attempt `Q8_0` on 1×T4 first; if OOM occurs, log explicitly and retry on 2×T4 with `split_mode = layer`, never truncating context.

## 4. Validation Gates (Before Accepting Any Model's Scores)

- **V1 (Vocabulary parity, every model & corpus):** `realkv_v1_tokens.py` verifies `detok_matches_hf_all == True` and `n_vocab_equals_hf_rows == True`. Any failure stops that model (`v1_failed`).
- **V2-lite (Plausibility & determinism, per model × weight type on FLORES-32 `f16/f16`):**
  1. All scored window NLLs are finite; pooled EN PPL ∈ `[2.0, 50.0]` for 7B–12B models (`[3.0, 150.0]` for 1.5B–2.4B Spectra models), pooled UK PPL ∈ `[2.0, 500.0]`. (Note: `Q3_K_M` or `TQ2_0` may have higher baseline PPL — recorded explicitly if outside `Q8_0` bounds; primary gate applies to `Q8_0` and `F16`.)
  2. Determinism repeat of `f16/f16` on windows 0–1 (EN and UK): pooled NLL ratio ∈ `[0.999, 1.001]` and max window `|ΔNLL| <= 0.01` nat (CPU runs: byte-identical).
  3. Run logs verify `flash_attn = enabled`, `kvdev` on `CUDA*` (or `CPU` for CPU runs), and `graph_splits` constant across KV cache configurations (no silent CPU fallback).
  4. GGUF tensor-type audit (`GGUFReader`) + GGUF SHA-256 recorded in `meta.json`.
  - No numbers from a model failing V1 or V2-lite are reported as confirmed results.

## 5. Statistics & Pre-Registered Verdicts (`P12a–P12f`)

All metrics are pooled over windows within `(corpus, language, model, backend, wtype)` relative to `f16/f16` of the exact same run (`rel_L = sum(dNLL_L) / sum(NLL_L_base)` in %, `R = rel_L - rel_EN` in pp, `kappa_L = sum(NLL_L_base) / sum(NLL_EN_base)`, `phi_L = N_L / N_EN`, `ratio_lt4` from `analyze_matched_difficulty.py` defined only if `ci_lo(en_matched) > 0`).
Bootstrap: 10,000 paired window-index resamples, `np.random.default_rng(0)` fresh per corpus, 95% percentile CIs.

- **P12a (QK-norm architecture):** On QK-norm models (`qwen3-8b-base`, `olmo-2-1124-7b`, `gemma-3-12b-it`, `mamaylm-gemma-3-12b-it-v1.0`, `lapa-v0.1.2-instruct`), FLORES-32 `Q8_0`, K=`q4_0` (`q4_0/f16` primary K-only and `q4_0/q4_0`): `confirmed` if `ci_hi(rel_en_pp) < 5.0`, `refuted` if `ci_lo(rel_en_pp) >= 5.0`, else `inconclusive`.
- **P12b (No bias, no QK-norm):** On `llama-3.1-8b`, `mistral-7b-v0.3` (and `eurollm-9b-instruct` if run), FLORES-32 `Q8_0`, K=`q4_0` (`q4_0/f16` and `q4_0/q4_0`): `confirmed` if `ci_hi(rel_en_pp) < 5.0`, `refuted` if `ci_lo(rel_en_pp) >= 5.0`, else `inconclusive`.
- **P12c (`q8_0/q8_0` neutrality):** Every model, FLORES-32 `Q8_0`, `q8_0/q8_0`: `confirmed` if `ci_lo(R_pp) >= -0.2` and `ci_hi(R_pp) <= 0.2`; `refuted` if `ci_hi < -0.2` or `ci_lo > 0.2`; else `inconclusive`.
- **P12d (Language gap under real damage):** Every `(model, wtype, KV)` cell on FLORES-32 EN/UK where pooled `rel_en_pp >= 1.0`: `confirmed` if `ci_lo(R_pp) > 0`, `refuted` if `ci_hi(R_pp) < 0`, else `inconclusive` (`not_applicable` when `rel_en_pp < 1.0`).
- **P12e (Weights × cache interaction):** Per model on FLORES-32 EN/UK, paired over windows: `ΔR_w = R(Q4_K_M, q4_0/q4_0) - R(Q8_0, q4_0/q4_0)` (each relative to its own wtype's `f16/f16` baseline): `confirmed` if `ci_lo(ΔR_w) >= 0`, `refuted` if `ci_hi(ΔR_w) < 0`, else `inconclusive`. Descriptive additivity interaction against the shared `(Q8_0, f16/f16)` baseline: `I_pp = R(Q4_K_M + q4_0/q4_0) - [R(Q4_K_M + f16/f16) + R(Q8_0 + q4_0/q4_0)]` with paired 95% CI (and similarly for `Q3_K_M` vs `F16` in phase (б)).
- **P12f (Spectra ternary weights, real engine):** On each Spectra size (`1.5B`, `2.4B`) on FLORES-32 EN/UK under `q4_0/q4_0` (paired over `spectra` ids): `Δ = ratio_lt4(TriLM) - ratio_lt4(FloatLM)`. Prerequisite: both `ratio_lt4_defined == True`, else `undefined`. `confirmed` if `ci_lo(Δ) > 0`, `refuted` if `ci_hi(Δ) < 0`, else `inconclusive`. Evaluated on CUDA (`Q8_0` vs `Q8_0`) and CPU (`TQ2_0` vs `Q8_0`, plus `Q8_0` vs `Q8_0` control).
- **Descriptive (no formal verdict):**
  - Scatter/trend of `R` vs `rel_EN` across all `(model × wtype × KV × language)` cells;
  - Gemma-3-12B-IT / MamayLM v1.0 / Lapa v0.1.2 triplet table (`φ_UK`, `κ_UK`, `rel_EN`, `rel_UK`, `R`);
  - Stability check across all non-verdict cells (fraction with `R > 0` when `rel_en_pp >= 1.0`, without multiple-testing significance claims).

## 6. What Cannot Be Claimed

- Numbers from any model whose V1 (or V2-lite) validation failed.
- Verdicts outside these pre-registered rules, on incomplete data, or on per-window comparisons.
- Causal attribution ("bias in QKV → collapse") from this architectural survey alone (correlation across models only; mechanism is tested in E6).
- Any conclusion about downstream tasks (NLL only).

# Amendment A1 (2026-12-18): Raw piece-concatenation V1 check (`detok_raw`) for BPE models with `clean_spaces=true`

Committed **before** relaunching `tenzo-survey-spectra-tq` v3 and **before** accepting any data from `llama-3.1-8b`, `olmo-2-1124-7b`, or Spectra models.

- **Cause found in `llama.cpp v1.2.0` (`src/llama-vocab.cpp`, lines 2490, 2503–2520, 2557–2567, 2631–2633, 4313–4375):** On `LLAMA_VOCAB_TYPE_BPE` vocabularies (`gpt-2`/`default` for Spectra, `llama3` for `Llama-3.1`, `olmo` for `OLMo-2`), `llama.cpp` defaults `clean_spaces = true` (whereas `qwen2` sets `clean_spaces = false` and SentencePiece defaults to `clean_spaces = false`). When `clean_spaces = true`, `llama_detokenize()` strips a preceding space before `[?!.,]` after concatenating token pieces. In our datasets, FLORES-32 window 5 (`en` and `uk`) and FLORES-11 `de` windows 3 and 11 contain `" ."`. Consequently, on Spectra (`spectra-tq` v2), `n_vocab_equals_hf_rows = true`, `ids_file_equals_hf_encode = 32/32`, and `tokenize_equal_windows = 32/32` (`tokenize_differing_positions = 0`) all passed identically against HF, while `detok_exact` was `31/32` solely because `llama_detokenize()` removed that space on window 5.
- **Amended V1 gate (`scripts/survey_v1_tokens.py` + `tools/llamacpp_score/llamacpp_tok_survey.cpp`):** Leaving T53's `realkv_v1_tokens.py` and `llamacpp_tok.cpp` untouched, E12 adds `--mode detok_raw` using raw piece concatenation via `llama_token_to_piece(v, tid, buf, len, /*lstrip=*/0, /*special=*/false)` without `clean_spaces` post-processing. V1 passes iff `n_vocab_equals_hf_rows == True`, `ids_file_equals_hf_encode == windows` for every language in the corpus, and `detok_raw_matches_hf_all == True` (exact match, or exact after removing one leading space for SPM). Legacy `detok_matches_hf_all == True` remains sufficient alongside `n_vocab_equals_hf_rows` and `ids_file_equals_hf_encode` for models already validated with `realkv_v1_tokens.py`.

# Amendment A2 (2026-12-18): Native no-BOS sensitivity arm for `Qwen3-8B-Base` (`qwen3-8b-base-nobos`)

Committed **before** scoring `qwen3-8b-base-nobos`, Phase (в) (`ml1`), and Phase (б) (`edge1`).

- **Diagnostic evidence (`validation/hf_v2_probe_qwen3-8b-base.json`, windows 0–1):**
  - `llama.cpp` CUDA (`Q8_0` from both `--outtype f16` and `--outtype bf16`) agrees with HF PyTorch `bfloat16` within 0.5–0.7% **with BOS=`151643`** (`ratio = 0.99432` EN: `1271.41` vs `1278.68`, `1.00660`/`1.00714` UK: `1806.35`/`1807.31` vs `1794.50`) and within 0.03–0.21% **without BOS** (`ratio = 0.99794` EN: `973.12` vs `975.12`, `0.99972` UK: `1367.68` vs `1368.06`; CPU `with_bos` also agrees: EN `1265.40`, UK `1807.45`).
  - However, `Qwen/Qwen3-8B-Base` sets `add_bos_token = false` (`tokenizer_config.json`, no native `bos_token`); `config.json` maps `bos_token_id = 151643` (`<|endoftext|>`). Prepending `<|endoftext|>` inflates HF PyTorch `bfloat16` PPL on windows 0–1 from **20.28 → 50.52** EN and **4.81 → 7.81** UK (e.g., window 0 position 1 jumps from `1.581` to `11.684` nats), and in `core1` `Q8_0` produces an anomalous `-0.52%` negative shift under `f16/q4_0` (`1271.41 → 1258.15` on windows 0–1).
- **Rule:**
  1. Keep `core1` `qwen3-8b-base` (`bos = 151643`) unchanged as the pre-registered primary run, annotated with the HF-verified `<|endoftext|>` BOS finding.
  2. Add a clean native no-BOS sensitivity arm `qwen3-8b-base-nobos` (`bos = -1`, using raw HF token IDs `flores{32,11}_qwen3_nobos_*.ids` matching `add_special_tokens=False` and validated via `survey_v1_tokens.py --bos -1`) on FLORES-32 (`Q8_0` & `Q4_K_M`, scheduled in `survey_core3.json`), and run `ml1` (Phase в) and `edge1` (Phase б) on `qwen3-8b-base-nobos` so cross-lingual and edge-weight results are free of `<|endoftext|>` prefix poisoning.

# Amendment A3 (2026-12-19): Substitute `lapa-12b-pt` after HF-verified V2-lite failure of `lapa-v0.1.2-instruct`; extend Phase (в)/(б) to `eurollm-9b-instruct` and Spectra

Committed **before** running `ml1`, `ml2`, `edge1`, or `edge2`.

- **Diagnostic evidence (`validation/hf_v2_probe_lapa-v0.1.2-instruct.json`, windows 0–1):**
  - `lapa-llm/lapa-v0.1.2-instruct` (`hf_revision: 10116908ee519a816cfcb4b4e90668ba8e0710a8`) passed V1 (`32/32` `detok_raw`) in `core2` but failed V2-lite (`Q8_0` EN PPL `75.56` > 50, UK PPL `779.63` > 500; `Q4_K_M` EN `70.86`, UK `936.24`).
  - Native HF PyTorch `bfloat16` (`AutoModelForImageTextToText`, `hf_v2_probe` in `core3`, windows 0–1) produces **EN PPL = `133.64`** (`nll = 1590.93`, 325 tokens) and **UK PPL = `1752.30`** (`nll = 2658.85`, 356 tokens; win 0 `487.65`, win 1 `6120.24`), matching `llama.cpp` `bf16→Q8_0` CUDA (`130.78` / `1723.78`, `f16/f16`) and CPU (`132.84` / `1742.98`). Thus the high raw-prose PPL is intrinsic to the SFT checkpoint rather than a GGUF conversion/scorer bug. `lapa-v0.1.2-instruct` scores remain permanently excluded.
- **Rules:**
  1. Register `lapa-12b-pt` (`lapa-llm/lapa-12b-pt`, ungated, license `gemma`, `sha: b8687549c90a72be2fca579664d3c6e0117b8c8d`, `Gemma3ForConditionalGeneration` with QK-norm and no QKV bias, `vocab_rows = 262208`, `bos = 2`, byte-identical `tokenizer.json` sha256 `8332e5faa6f7b459e807033e1be87ec09697b04524bc01f5961a98ce8224d5d1` to `lapa-v0.1.2-instruct`) as the clean base substitute. It reuses `flores{32,11}_lapa_*.ids` and borrows `tokenizer.model` from `lapa-llm/lapa-v0.1.2-instruct` solely for `convert_hf_to_gguf.py` packing, subject to passing full V1 and V2-lite (`EN PPL ∈ [2.0, 50.0]`, `UK PPL ∈ [2.0, 500.0]`). On passing, `lapa-12b-pt` enters P12a, P12c, P12d, P12e, and the descriptive Gemma-3 triplet alongside `gemma-3-12b-it` and `mamaylm-gemma-3-12b-it-v1.0`.
  2. Extend Phase (в) (`flores11` 6-language `Q8_0` slice in `ml1`) to include `eurollm-9b-instruct` and all 4 Spectra models (`spectra-{trilm,floatlm}-{1.5b,2.4b}`), and extend Phase (б) (`F16`/`Q3_K_M` edge weights in `edge1`) to include `eurollm-9b-instruct`.

# Amendment A4 (2026-12-19): Attention Rotation Off Repeat (`LLAMA_ATTN_ROT_DISABLE=1`)

Committed **before** any `rot off` survey data exists.

- **Finding from T54 (`origin/claude/2026-12-19-ggmlbridge`, `src/llama-kv-cache.cpp:302-345`):** `llama.cpp` at pin `7b923e60af99239b876f33c192b736623ab573cf` applies a Hadamard rotation by default to quantized K (and quantized V) prior to cache storage (logged as `n_rot_k` / `n_rot_v`, 0 for unquantized `f16`). Setting `LLAMA_ATTN_ROT_DISABLE=1` disables this rotation (logged as `llama_kv_cache: attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)`, `n_rot_k = 0`, `n_rot_v = 0`). Therefore, **all prior E12 survey rows** (`backend` = `cuda` or `cpu-avx2-kaggle`) are **`rot on`**.
- **Repeat scope (`rot off`, backend tag `cuda-norot`):**
  - Models: all **12 validated survey models**: `qwen3-8b-base-nobos`, `olmo-2-1124-7b`, `gemma-3-12b-it`, `mamaylm-gemma-3-12b-it-v1.0`, `lapa-12b-pt`, `llama-3.1-8b`, `mistral-7b-v0.3`, `eurollm-9b-instruct`, `spectra-trilm-1.5b`, `spectra-floatlm-1.5b`, `spectra-trilm-2.4b`, `spectra-floatlm-2.4b`. Excluded: V2-failed `lapa-v0.1.2-instruct` and `<|endoftext|>` BOS-artifact duplicate `qwen3-8b-base`.
  - Weights: `Q8_0` (pinned HF revisions and mirror sha256 identical to `rot on` runs).
  - Corpus: `FLORES-32` EN/UK (32 windows, exact same `ids/` as `rot on`).
  - KV configurations: `f16/f16`, `q8_0/q8_0`, `q4_0/f16`, `f16/q4_0`, `q4_0/q4_0` (flash attention enabled, `LLAMA_ATTN_ROT_DISABLE=1`).
  - Output directories: `results/2026-12-19_survey/scores/flores32/<model>.cuda-norot.q8_0/`; exact same 36-column `table_survey.csv` schema matching `table_realkv.csv`.
- **Mandatory verification gates for every `rot off` run:**
  1. V1 token/vocab gate passed (same `ids/` and GGUF `Q8_0` sha256 matching `meta.json`).
  2. V2-lite passed (`f16/f16` EN/UK PPL in bounds, determinism `max_abs_window_dNLL <= 0.01`, `fa_enabled_count > 0`, `splits_constant == True`, CUDA KV buffer) and `f16/f16` consistency checked against `rot on`.
  3. **Rotation-off log verification (hard gate):** `llamacpp_score_survey` aborts (`exit 12`) if `LLAMA_ATTN_ROT_DISABLE=1` is active and any KV context log lacks `attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)`, `n_rot_k = 0`, or `n_rot_v = 0`; every score-file header records `rot=<na|off|on> n_rot_k=<int> n_rot_v=<int> rot_disabled=<0|1>`, and `run_v2_lite` / `analyze_survey.py` verify all 5 KV contexts in `run.log` and all headers.
- **Verdict reporting:** P12a, P12b, and P12c (and descriptive P12d / stability checks) are evaluated and reported **separately** for `rot on` and `rot off`, alongside a paired `rot on` vs `rot off` comparison table per model and KV configuration.
- **Budget:** Cumulative GPU limit for E12 + Block 1 (`rot off`) is **≤ 20.0 GPU-h** (including 11.09 GPU-h already spent; ≤ 8.91 GPU-h remaining). Only 1 Kaggle GPU kernel runs at a time.
