# E8 — Ternary vs Float Weights Under KV-Cache Quantization (Spectra Suite, Pre-Registered)

- **Branch / worktree:** `agent2/2026-12-19-spectra` (from `claude/2026-12-18-kvlib@12f0f0b`), `~/CLionProjects/tenzo-spectra`.
- **Pre-registered:** `2026-12-19`, committed **before** pushing any Kaggle run or computing any E8 score.
- **Motivation:** The survey agent evaluated Spectra (`FloatLM` vs `TriLM_Unpacked`, 1.5B and 2.4B) in `llama.cpp` (`q4_0/q4_0`), where English damage was tiny (`rel_EN = 0.04–0.29%`) and all 6 `P12f` comparisons were `inconclusive` due to a noisy `ratio_lt4` denominator. In the `tenzo.kv` simulator under `S3+s4r32`, KV quantization damage is large enough to yield a well-defined `ratio_lt4` test of whether natively ternary weights themselves make KV-cache quantization more fragile across languages.

---

## 1. Controlled Model Pairs (`SpectraSuite`, Apache-2.0, ungated)

All six checkpoints share the `LlamaForCausalLM` architecture (`tie_word_embeddings=False`, `max_position_embeddings=2048`, `bos_token_id=0`, `head_dim=64`, MHA `Q=KV`), 300B-token pretraining budget, and the **exact same `tokenizer.json`** (HF git blob `eb39a3d940ed41b696b46287f39ba3b76aad03f6`, `sha256: 870f4e2baa6b683221fa52004d5d6f40ab8c9d31961617304b78c910c2c3caf2`), differing only in float (`FloatLM_*`) vs unpacked ternary (`TriLM_*_Unpacked`) weights:

| Size | Key | HF Repo | Pinned Revision (SHA) | Arch (`L/H/Q=KV/d/I/V`) | Est. Params | `fp32` Size |
|---|---|---|---|---|---:|---:|
| `560M` | `floatlm-560m` | `SpectraSuite/FloatLM_560M` | `8b7c0b6850610665db11008b8902f8e04947fdf5` | `24/1280/20/64/3072/50304` | `569.2M` | `2.28 GB` |
| `560M` | `trilm-560m` | `SpectraSuite/TriLM_560M_Unpacked` | `5bf1f28cbac165628fe1777d56b91c6afb5c039b` | `24/1280/20/64/3072/50304` | `569.2M` | `2.28 GB` |
| `1.5B` | `floatlm-1.5b` | `SpectraSuite/FloatLM_1.5B` | `54b6956ab3c24136c42a9551a3d3c0ef2846ff94` | `24/2048/32/64/6144/50432` | `1515.2M` | `6.06 GB` |
| `1.5B` | `trilm-1.5b` | `SpectraSuite/TriLM_1.5B_Unpacked` | `444d5b303d78ff34be544d5a7d0e7c7bd2545fbe` | `24/2048/32/64/6144/50432` | `1515.2M` | `6.06 GB` |
| `2.4B` | `floatlm-2.4b` | `SpectraSuite/FloatLM_2.4B` | `6107a85d9bc1af65262cfe7233a8dfc08a44da22` | `30/2304/36/64/7680/50304` | `2461.3M` | `9.85 GB` |
| `2.4B` | `trilm-2.4b` | `SpectraSuite/TriLM_2.4B_Unpacked` | `f7f0523855503e83f90d6f0e0f79daa61fabe8d1` | `30/2304/36/64/7680/50304` | `2461.3M` | `9.85 GB` |

- **Why these three sizes:** zero `head_dim` confound (`d = 64` at every size); all three fit comfortably on a single Tesla T4 (`15,360 MiB`) in `fp32`; `1.5B` and `2.4B` directly match the survey agent's `llama.cpp` runs.

---

## 2. Data (No Raw Text Stored)

- **Corpus:** FLORES-200 devtest, the exact 32 parallel EN/UK windows of H3 (`results/2026-11-24_agent2/H3/flores_windows_meta.json`, verified via `encode_parallel_windows` `sha256_16` text checks, `max_scored=1023`, zero truncation).
- **Files:**
  - `results/2026-12-19_spectra/ids/flores_spectra_en.ids` (`32` windows, `5,833` scored tokens, max `217`, `sha256: c5f91b39ee4f55cb3cc16b068f530c69412db57aebd0057ea9b51b9113a90a1b`)
  - `results/2026-12-19_spectra/ids/flores_spectra_uk.ids` (`32` windows, `17,447` scored tokens, max `597`, `sha256: 29d8d02de03cb11288d337b0a5827a1ee6dc0698afd90e1f99b4c022984c8f3d`)
  - Identical `sha256` to `agent2/2026-12-19-survey:results/2026-12-19_survey/ids/flores32_spectra_{en,uk}.ids`. `φ_UK = 17,447 / 5,833 = 2.9911` is identical across all six models.

---

## 3. Compute Regime, Schemes, and Replicate

- **Engine & runner:** `tenzo.kv.cli` (`HFRunner`), `device=cuda`, `dtype=fp32` (weights and activations in fp32, log-softmax in fp64, TF32 off), `--chunk 8`, `--check` (base-vs-eager parity and LM-head checks on window 0).
- **Hardware:** Kaggle Tesla T4 (`notebooks/kaggle_jobs/spectra_e8.json`, slug `tenzo-kv-spectra-e8`, `parallel=true`, `timeout_s=7200`).
- **Schemes (primary unperturbed runs in `results/2026-12-19_spectra/scores/<model>/`):** `fp`, `tenzo_int8`, `S3+s4r32` (primary), `S3V4+s4r32`.
- **Numerical replicate (descriptive, A1 rule of `kvlib`, in `results/2026-12-19_spectra/replicate/<model>/`):** `fp`, `S3+s4r32` with `--perturb-eps 1e-6` (`--perturb-seed 1`).
- **Budget:** `<= 6` Kaggle GPU-hours (estimated `~0.5–0.7` GPU-hours on T4×2), at most one GPU kernel active at a time; never cancel foreign kernels.

---

## 4. Statistical Protocol and Pre-Registered Verdict Rules (`S3+s4r32`)

- **Bootstrap:** `10,000` paired resamples over the `32` windows (`np.random.default_rng(0)`, shared across all six models so `TriLM − FloatLM` contrasts are strictly paired by window), `95%` percentile CIs.
- **Metrics:**
  - `rel_L = 100 * (ΣΔ_L / ΣB_L)` (percentage points / relative % loss vs `fp`);
  - `R_pp = rel_UK − rel_EN`;
  - `κ_UK = B_UK / B_EN` (total base NLL ratio);
  - `φ_UK = N_UK / N_EN` (`2.9911`, constant across all six models);
  - `ratio_lt4` and `diff_lt4`: matched-difficulty UK/EN damage on tokens with base NLL `< 4`, computed via `scripts/analyze_spectra_e8.py`, which wraps the committed `scripts/analyze_matched_difficulty.py` and `scripts/analyze_disparity_decomposition.py` without editing them (asserting EuroLLM guard `1.60 [1.17, 2.41]`).
- **Undefined-ratio guard:** at size `s`, `ratio_lt4` is defined for a model iff **both** `ci_lo(en_matched) > 0` **and** `ci_lo(rel_EN) > 0`. If either `TriLM_s` or `FloatLM_s` fails this guard, `P8a(s)` is **`inconclusive`** («невизначено»).

### Verdict rules (evaluated on primary unperturbed `S3+s4r32` runs)

- **P8a (matched-difficulty disparity ratio, per size `s ∈ {560M, 1.5B, 2.4B}`):**
  Let $\Delta_{\text{ratio}}(s) = \text{ratio\_lt4}(\text{TriLM}_s) - \text{ratio\_lt4}(\text{FloatLM}_s)$ (paired window bootstrap):
  1. `inconclusive` if `ratio_lt4` is undefined for either `TriLM_s` or `FloatLM_s`;
  2. `confirmed` if $\Delta_{\text{ratio}}(s) > 0$ and 95% CI lower bound `> 0`;
  3. `refuted` if $\Delta_{\text{ratio}}(s) < 0$ and 95% CI upper bound `< 0`;
  4. `inconclusive` otherwise.
  - **Overall P8a:** `confirmed` iff 3/3 sizes `confirmed`; `refuted` iff 3/3 sizes `refuted`; `inconclusive` otherwise (per-size verdicts always reported explicitly).

- **P8b (relative loss on both languages, per size `s ∈ {560M, 1.5B, 2.4B}`):**
  Let $\Delta\text{rel}_{\text{UK}}(s) = \text{rel}_{\text{UK}}(\text{TriLM}_s) - \text{rel}_{\text{UK}}(\text{FloatLM}_s)$ and $\Delta\text{rel}_{\text{EN}}(s) = \text{rel}_{\text{EN}}(\text{TriLM}_s) - \text{rel}_{\text{EN}}(\text{FloatLM}_s)$ (paired window bootstrap):
  1. `confirmed` iff **both** $\Delta\text{rel}_{\text{UK}}(s)$ and $\Delta\text{rel}_{\text{EN}}(s)$ have 95% CI lower bound `> 0`;
  2. `refuted` iff **both** have 95% CI upper bound `< 0`;
  3. `inconclusive` otherwise (individual EN and UK contrasts reported explicitly).
  - **Overall P8b:** `confirmed` iff 3/3 sizes `confirmed`; `refuted` iff 3/3 sizes `refuted`; `inconclusive` otherwise.

- **Replicate stability (descriptive, A1 rule):** P8a and P8b are recomputed on `replicate/` (`--perturb-eps 1e-6`). Primary verdicts come only from unperturbed runs; any size where primary and replicate disagree is explicitly flagged `unstable`.
- **Descriptive context (no verdict rule):** `κ_UK` of `TriLM` and `FloatLM` side-by-side at every size (and `Δκ_UK`, noting that if `TriLM` has higher `κ_UK` than `FloatLM` at matched size/tokens, any disparity difference is partially confounded with weaker base language competence), `diff_lt4`, `R_pp`, Kitagawa decomposition, and secondary schemes `tenzo_int8` and `S3V4+s4r32`.
