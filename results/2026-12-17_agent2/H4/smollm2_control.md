# H4 Control: Full-Precision Low-UK-Competence Model (`HuggingFaceTB/SmolLM2-1.7B`)

## Plan

### Research Question
Is BitNet-b1.58-2B-4T's high per-token Ukrainian fragility (`ratio_lt4 = 7.49×` on FLORES-32, `4.77×` on NTREX-24) explained by **weak language competence** (`κ`) or by **ternary weights**? `SmolLM2-1.7B` is a full-precision (`bfloat16`) English-centric Llama model of similar parameter count (`~1.7B`) expected to have weak Ukrainian competence (`κ_UK >= 2.5`).

### Model, Hardware & Runner Protocol
- **Model:** `HuggingFaceTB/SmolLM2-1.7B` (`LlamaForCausalLM`, `24` layers, `32` query heads, `32` KV heads, `head_dim = 64`, `vocab_size = 49152`, `tie_word_embeddings = true`, `rope_theta = 130000`, `torch_dtype = bfloat16`).
- **Disk check prior to weight download:** `df -B1 /` = `11,235,020,800` bytes (`10.46 GiB` / `11.24 GB` free `>= 9.5 GB`). Only `config.json` (`635` B) and `model.safetensors` (`3,422,777,952` B = `3.19 GiB`) will be downloaded into `~/tenzo-refs/hf/smollm2-1.7b/` alongside the existing `tokenizer.json` and `tokenizer_config.json`, leaving `~7.27 GiB` (`~7.8 GB`) free (`>= 6.0 GB` floor).
- **Runner:** `kv_eval_lib.EuroLLMRunner` (loads `bfloat16` weights and casts each layer's linear projections to `float32` on the fly with `attn_implementation="eager"` and `kv_ptq` `head_dim = 64` parametrization; `dtype` recorded in `meta.json`).
- **Memory & scheduling:** Single heavy process via `systemd-run --user --scope -p MemoryMax=6G -p MemorySwapMax=0 -- nice -n 19 ionice -c3` after verifying `MemAvailable >= 8 GB`.
- **Parity check:** Unpadded `B=1` HF eager vs layer-major `score_seqs` verified on `en[0]` and `uk[0]` (`max_abs_lp_diff < 1e-5`) for `fp`, `tenzo_int8`, and `S3+s4r32`.

### Corpora & Evaluation Matrix (`N = 32` primary; `N = 24` secondary if clock allows)
- **Primary corpus — `FLORES-32` EN/UK (`N = 32`):**
  - Exact same 32 parallel windows (`windows_flores_texts.json`, `0` 32-gram overlap) used for BitNet, EuroLLM-1.7B, and Qwen2.5-1.5B, prepending `bos_token_id = 0` (`<|endoftext|>`) so scored token count = `len(ids) - 1`.
  - Pre-check (`2026-11-26-H4-tok`): UK max `819` scored tokens (`0 > 1023`), `ctx = 1024`, `0` windows dropped.
  - Schemes: `fp` (baseline), `tenzo_int8`, `S3+s4r32`.
- **Secondary corpus — `NTREX-24` EN/UK (`N = 24`, conditional on `D5` clock cutoff after H3 & H2-fi):**
  - Run only if time before `08:15` allows finishing well before `08:30`. Both EN and UK will be trimmed at the exact same sentence boundary so UK `<= 2047` scored tokens (`ctx = 2048`), reporting the exact count and extent of trimmed articles.

### Metrics & Statistical Convention
- **Pooling & bootstrap:** `rel_L = Σ_w Δ_w / Σ_w B_w` (pooled), `R = rel_UK - rel_EN` (pp), `D = (ΣΔ_UK - ΣΔ_EN) / W`, `φ = N_UK / N_EN`, `κ = B_UK / B_EN`, matched-difficulty `ratio_lt4` (`b < 4`, via `scripts/analyze_matched_difficulty.py`), and Kitagawa decomposition (`scripts/analyze_disparity_decomposition.py`).
- **Inference:** `10,000` paired window bootstrap resamples, `seed = 0`, 95% percentile CIs; cross-model difference vs EuroLLM FLORES-32 (`ratio_lt4 = 1.60 [1.17, 2.41]`).

### Decision Rule (Pre-registered on 2026-11-26, prior to weight download)
- **`not_ternary_specific`** (*не специфічно для тернарних ваг*): `κ_UK >= 2.5` AND `ratio_lt4 >= 3.0`, AND its 95% CI does **not** overlap EuroLLM-1.7B's FLORES-32 `ratio_lt4` 95% CI (`1.60× [1.17, 2.41]`).
- **`ternary_weights`** (*тернарні ваги*): `κ_UK >= 2.5` AND `ratio_lt4 <= 2.0`.
- **`uninformative_control`** (*контроль неінформативний*): `κ_UK < 2.5`.
- **`inconclusive`** (*невизначено*): otherwise, OR if `FLORES-32` and `NTREX-24` give conflicting verdicts.

### Caveat
In `SmolLM2-1.7B`, `φ_UK = 3.92×` on FLORES-32, so `R` and `excess` confound tokenizer fertility with per-token fragility. The answer to the H4 question comes from **`ratio_lt4`**.
