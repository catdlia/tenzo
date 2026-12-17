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

---

## Results (`FLORES-32`, `N = 32`, `2026-12-17`)

### 1. Run Verification & Provenance
- **Checkpoint & dtype (`scores/smollm2/meta.json`):** `HuggingFaceTB/SmolLM2-1.7B` (`~/tenzo-refs/hf/smollm2-1.7b/model.safetensors`, `sha256_16 = 1193528982f4ac0c`), loaded in `torch.bfloat16` with per-layer `float32` linear projection casts, `float32` `kv_ptq` (`head_dim = 64`), and `float32` softmax/log-softmax.
- **Data & windows:** `FLORES-32` (`N = 32`, `0` windows dropped, max UK scored tokens `819 <= 1023`, `ctx = 1024`, `BOS = 0`). Token totals: `EN = 6,032` (`188.50/win`), `UK = 23,654` (`739.19/win`), **`φ_UK = 3.9214 [3.8078, 4.0364]`**.
- **`B=1` HF eager parity (`scores/smollm2/batch_identity.json`):** `max_abs_lp_diff = 0.000e+00` on `fp`, `tenzo_int8`, and `S3+s4r32`.
- **Resource footprint:** `MemoryMax = 6G` (`systemd-run`), scoring peak RSS `4.54 GB` (post-run `read_bytes()` sha256 peak `6.97 GB` / `6.968 GB`), runtime `10,074.7 s`, post-run disk free `7.85 GiB >= 6.0 GB` (`9.15 GiB` immediately after download).
- **Convention:** All `rel` and `R` values use pooled `ΣΔ / ΣB` (`10,000` paired window bootstrap resamples, `seed = 0`).

### 2. Core FLORES-32 Metrics Across `SmolLM2-1.7B` & Comparison Models

| Model | Precision / Head Dim | Scheme | `φ_UK` | `κ_UK` [95% CI] | `EN rel` | `UK rel` | `D` (nats/win) [95% CI] | `R` (pp) [95% CI] |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `SmolLM2-1.7B` | `bf16→fp32`, `D=64` | `tenzo_int8` | `3.92×` | `2.224 [2.146, 2.301]` | `+0.03%` | `+0.07%` | `+0.63 [+0.08, +1.17]` | `+0.04 [-0.02, +0.09]` |
| `SmolLM2-1.7B` | `bf16→fp32`, `D=64` | `S3+s4r32` | `3.92×` | `2.224 [2.146, 2.301]` | `+1.24%` | `+8.86%` | `+98.76 [+89.06, +108.67]` | `+7.63 [+6.75, +8.56]` |
| `BitNet-b1.58-2B-4T` | ternary weights, `D=128` | `S3+s4r32` | `1.69×` | `2.892` | `+0.04%` | `+1.26%` | `+20.85 [+15.01, +26.85]` | `+1.22 [+0.83, +1.64]` |
| `EuroLLM-1.7B` | `bf16→fp32`, `D=128` | `S3+s4r32` | `1.48×` | `1.268` | `+0.24%` | `+0.71%` | `+3.66 [+0.92, +6.42]` | `+0.47 [+0.04, +0.91]` |
| `Qwen2.5-1.5B` | `bf16→fp32`, `D=128` | `S3+s4r32` | `2.53×` | `1.936` | `+22.70%` | `+54.26%` | `+453.63 [+422.49, +485.28]` | `+31.56 [+27.12, +35.95]` |

### 3. Matched-Difficulty Ratio & Kitagawa Decomposition (`S3+s4r32`, `FLORES-32`)

| Model | `ratio_lt4` (`b<4`) [95% CI] | `matched_d` EN / UK (`b<4`) | `ratio_all` [95% CI] | `D` (`all`) | Fertility % (`all` / `lt4`) | Comp. % (`all` / `lt4`) | Fragility % (`all` / `lt4`) |
|---|---|---|---|---:|---:|---:|---:|
| `SmolLM2-1.7B` | **`3.63×` [`3.01`, `4.52`]** | `0.0515` / `0.1870` | `1.32×` [`0.67`, `2.07`] | `+98.76` | `+20%` / `+24%` | `+40%` / `-3%` | **`+41%` / `+79%`** |
| `BitNet-b1.58-2B-4T` | `7.49×` [`5.51`, `11.17`] | `0.0192` / `0.1441` | `—` (EN CI ≤ 0) | `+20.85` | `+1%` / `-0%` | `-43%` / `-1%` | `+142%` / `+101%` |
| `EuroLLM-1.7B` | `1.60×` [`1.17`, `2.41`] | `0.0242` / `0.0388` | `—` (EN CI ≤ 0) | `+3.66` | `+18%` / `+47%` | `-4%` / `-25%` | `+87%` / `+77%` |
| `Qwen2.5-1.5B` | `1.79×` [`1.56`, `2.08`] | `0.8415` / `1.5101` | `1.61×` [`1.38`, `1.91`] | `+453.63` | `+42%` / `+43%` | `+11%` / `+2%` | `+47%` / `+55%` |

- **Cross-model `ratio_lt4` contrasts (paired bootstrap, `N = 32`):**
  - `SmolLM2 − EuroLLM = +2.03× [+1.14, +2.93]` (`P(<=0) = 0.0002`); 95% CIs `[3.01, 4.52]` vs `[1.17, 2.41]` do not overlap.
  - `BitNet − SmolLM2 = +3.86× [+2.00, +7.30]` (`P(<=0) = 0.0000`).
- **Per-bin `S3+s4r32` mean extra NLL (`mean_d`, EN vs UK) in `SmolLM2-1.7B`:**
  - `<0.05`: `+0.0331` vs `+0.1327`; `0.05-0.3`: `+0.0333` vs `+0.3091`; `0.3-1`: `+0.0641` vs `+0.3115`; `1-2`: `+0.0618` vs `+0.2231`; `2-4`: `+0.0502` vs `+0.0336`; `4-7`: `+0.0001` vs `-0.2232`; `>=7`: `-0.0236` vs `-0.5101`.

### 4. Pre-Registered Verdict & Interpretation

- **Pre-registered verdict (strictly per `## Plan`):** **`uninformative_control`** (*контроль неінформативний*), because **`κ_UK = 2.2239 [2.1459, 2.3007] < 2.5`** on `FLORES-32`.
- **Why `κ_UK` fell below `2.5` while `ratio_lt4` reached `3.63×`:**
  - Under `SmolLM2-1.7B`'s English-centric BPE tokenizer, Ukrainian is fragmented into `3.92×` as many tokens as English (`739.2` vs `188.5` per window), lowering per-token entropy (`1.608` nats/tok UK vs `2.836` EN) while total NLL for the identical text is `2.224×` English (`38,043` vs `17,106` nats; cf. `EuroLLM` `1.268×`, `BitNet` `2.892×`).
  - Even though `κ_UK = 2.22 < 2.5` disqualifies `SmolLM2-1.7B` as a `>= 2.5` control under the pre-registered rule, the **descriptive/exploratory observation** is noteworthy: this full-precision (`bfloat16`) model still exhibits `ratio_lt4 = 3.63× [3.01, 4.52]` (exceeding `3.0` and well above full-precision `EuroLLM` `1.60× [1.17, 2.41]`), while remaining ~2× lower than `BitNet` (`7.49×`). Notice also two confounds separating `SmolLM2` from `BitNet`: `head_dim = 64` (vs `128`) and `φ_UK = 3.92×` (vs `1.69×`).
- **What cannot be claimed:** Under the strict pre-registered rule (`κ_UK < 2.5`), H4 cannot conclusively resolve whether BitNet's `7.5×` fragility is caused by ternary weights vs weak competence (`uninformative_control`); `NTREX-24` was not yet run at this stage.

