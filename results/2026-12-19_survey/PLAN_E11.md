# Plan: E11 Cross-Validation Model (`log(rel_L / rel_EN) ~ log(kappa_L) + log(phi_L)`)

**Pre-registration commit rule:** Committed alongside `scripts/analyze_e11.py` and `python/tests/test_analyze_e11_synthetic.py` BEFORE any E12 survey score exists. Final full-data run happens only once all branches complete (no later than 2026-12-30); earlier runs are labeled `preliminary — incomplete data`.

## 0. Honest Inventory of Already-Seen Data (Prior to E12)

The following datasets already exist in the repository and were seen before writing this plan:
1. **T53 (`results/2026-12-19_realkv/table_realkv.csv`, `llama.cpp v1.2.0`):**
   - `qwen2.5-1.5b` (CPU `Q8_0`, `F16`, `Q4_K_M` exploratory; FLORES-32 EN/UK);
   - `qwen2.5-7b` (CUDA `Q8_0`; FLORES-32 EN/UK — `v2_status=failed` against `legacy`, passes A4 `legacy32` diagnostic);
   - `gemma-2-9b-it`, `mamaylm-gemma-2-9b-it-v0.1`, `bggpt-gemma-2-9b-it-v1.0` (CUDA `Q8_0`; FLORES-32 EN/UK and `flores11` EN/BG).
2. **`tenzo.kv` Simulator & Golden C++ Reference:**
   - H3 (`results/2026-11-24_agent2/H3/scores/`): `bitnet`, `eurollm`, `qwen` (FLORES-32 EN/UK);
   - H2 (`results/2026-11-26_agent2/H2/scores/`): `bitnet`, `eurollm` (`flores11`: 10 non-EN languages `de, pl, uk, bg, fr, cs, hu, el, es, fi`);
   - H4 (`results/2026-12-17_agent2/H4/scores/`): `smollm2` (`SmolLM2-1.7B`, FLORES-32 EN/UK);
   - H4b (`results/2026-12-18_kvlib/h4b/scores/`): `olmo-2-1b` (FLORES-32 EN/UK);
   - H5 (`results/2026-12-18_kvlib/h5/scores/`): `qwen2.5-0.5b`, `qwen2.5-1.5b`, `qwen2.5-3b` (FLORES-32 EN/UK, T4 `fp32`).
   - T30 (`results/2026-11-20_overnight/part2/second_model/`): `qwen2.5-1.5b` (16 EN WikiText2 + 16 UK Kobza windows, non-parallel).
3. **Tenzo C++ (`tenzo_cpp`, T30):**
   - `results/2026-11-19_overnight/ppl_kv_v2/` & `ppl_kv_v2_uk/` (`BitNet-b1.58-2B`, `fp32`, `int8_fused`, `tl1_fused`, `popcount_fused`; 16 EN / 8 UK non-parallel windows).

**Testing priority:** Because the datasets above were already seen, E11 verdicts S1–S3 are evaluated on the full pooled dataset AND separately on the **unseen-only subset** (E12 survey models + future E6/E7/E8 CSV inputs) so out-of-sample generalization is transparent.

## 1. Unit of Analysis & Inclusion Filter

- **Cell:** Unique tuple `(model, engine_backend, wtype, kv_config, corpus, language L != en)` containing `rel_en_pp`, `rel_en_pp_lo`, `rel_en_pp_hi`, `rel_l_pp`, `rel_l_pp_lo`, `rel_l_pp_hi`, `R_pp`, `R_pp_lo`, `R_pp_hi`, `kappa`, `phi`, and `v2_status`.
- **Engine labels (`engine_backend`):**
  - `llama.cpp_cuda` (`engine == llama.cpp`, `backend == cuda`)
  - `llama.cpp_cpu` (`engine == llama.cpp`, `backend` starts with `cpu`)
  - `tenzo.kv_sim` (`tenzo.kv` / simulator scores and `second_model` / `H3` `bitnet` simulator)
  - `tenzo_cpp` (`Tenzo` C++ engine from T30 `ppl_kv_v2`)
- **Primary inclusion rule:**
  - `rel_en_pp >= 1.0` (damage must be non-trivial so `rel_L / rel_EN` is numerically stable);
  - `v2_status != "failed"` (failed validation runs excluded; an exploratory sensitivity pass including A4-diagnosed rows may be reported separately, never mixed into the primary verdict).
- **Log-ratio rule (S2/S3):** `y = log(rel_l_pp / rel_en_pp)` requires `rel_l_pp > 0`. Any cell satisfying `rel_en_pp >= 1.0` with `rel_l_pp <= 0` is counted as a failure of S1 (`R_pp <= 0`), logged explicitly, and excluded from the log-regression fit with an audit count.

## 2. Pre-Registered Verdicts (`S1`, `S2`, `S3`)

- **S1 (Sign consistency under damage):** Let `p_pos` be the fraction of qualifying cells (`rel_en_pp >= 1.0`, valid V2) where `R_pp > 0` AND `R_pp_lo > 0`.
  - `confirmed` if `p_pos >= 0.80` (reported for all qualifying cells AND unseen-only cells);
  - `refuted` if `p_pos < 0.50`;
  - `inconclusive` otherwise.
- **S2 (Joint log-linear model + model-cluster bootstrap):**
  - OLS model: `log(rel_L / rel_EN) = a + b * log(kappa_L) + c * log(phi_L) + eps`.
  - Cluster bootstrap: 10,000 resamples of unique `model` clusters with replacement, `np.random.default_rng(0)`, refitting OLS on every resample that has ≥ 3 distinct `(kappa, phi)` points (95% percentile CI on `a`, `b`, `c`).
  - Verdict on `b`: `confirmed` if `ci_lo(b) > 0`; `refuted` if `ci_hi(b) < 0`; else `inconclusive`.
- **S3 (Leave-one-out cross-validation):**
  - **Leave-one-model-out (LOMO):** For each distinct `model` `m` with ≥ 1 qualifying log-ratio cell, fit OLS (`S2`) and the null intercept-only model (`y_hat = mean(y_train)`) on all cells with `model != m`. Compute held-out `MAE_model(m)` and `MAE_null(m)` on `m`'s cells.
  - **Leave-one-engine-out (LOEO):** For each distinct `engine_backend` `e`, fit OLS (`S2`) and null on `engine_backend != e`, evaluate `MAE_model(e)` vs `MAE_null(e)` on `e`.
  - Verdict (LOMO): Let `n_beat` be the number of held-out models where `MAE_model(m) < MAE_null(m)` out of `N_models`. `confirmed` if `n_beat / N_models >= 2/3`; `refuted` if `n_beat / N_models < 1/2`; else `inconclusive`. LOEO results are reported per engine alongside LOMO.

## 3. Script & Synthetic Self-Test

`scripts/analyze_e11.py` reads `table_*.csv` files (merged by CSV paths, never branch merges) plus raw simulator/T30 directories in the repo, and is tested via `python/tests/test_analyze_e11_synthetic.py` on synthetic datasets prior to any E12 data.

---

# Amendment E11-A1 (2026-12-19): Separating `llama.cpp rot on` vs `llama.cpp rot off` in LOEO

Written **before** any `rot off` survey data exists (after T54's finding that `llama.cpp` `7b923e6` enables Hadamard K/V rotation by default unless `LLAMA_ATTN_ROT_DISABLE=1`).

1. **Rotation-aware `engine_backend` labels (fine-grained LOEO, `S3_loeo_all`):**
   - `llama.cpp_cuda_rot_on`: `engine == llama.cpp`, `backend == cuda` (default, rotation enabled);
   - `llama.cpp_cpu_rot_on`: `engine == llama.cpp`, `backend` starts with `cpu` without `-norot`/`norot` (rotation enabled);
   - `llama.cpp_cuda_rot_off`: `engine == llama.cpp`, `backend` is `cuda-norot` (or `rot == "off"`);
   - `llama.cpp_cpu_rot_off`: `engine == llama.cpp`, `backend` starts with `cpu` with `-norot`/`norot` (or `rot == "off"`);
   - `tenzo.kv_sim`, `tenzo_cpp`: unchanged.
2. **Engine-family rotation group LOEO (`S3_loeo_rot_group`):**
   - `llama.cpp_rot_on` (both CUDA and CPU `rot on`), `llama.cpp_rot_off` (both CUDA and CPU `rot off`), `tenzo.kv_sim`, `tenzo_cpp`.
   - `llama.cpp rot on` and `llama.cpp rot off` are strictly distinct held-out engines in leave-one-engine-out cross-validation (`S3`).
