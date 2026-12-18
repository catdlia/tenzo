# Plan: KV-cache quantization in a real engine (llama.cpp) × languages (T53, 2026-12-19)

Committed before any score with a quantized KV cache exists. Amendments are appended as `# Amendment A<n>` and committed
**before** the data they concern, with the reason. Nothing below is changed in place after the first run.

## 0. What is tested, and what is not

The paper's quality numbers come from the PyTorch fake-quant simulator (`tenzo.kv`). People switch on KV quantization
in llama.cpp (`-ctk` / `-ctv`). This run checks, on the same parallel FLORES windows, whether four claims of the paper
hold on the real cache types of llama.cpp:

1. the EN/UK inequality exists in the real engine;
2. it is produced by V, not by K;
3. at equal memory `K q4_0 + V q8_0` is better than `K q8_0 + V q4_0` for the disparity;
4. in a pair "base → language adaptation" with the **same tokenizer**, the damage per token is smaller where the model
   knows the language better.

Only next-token NLL on FLORES windows is measured. Nothing is claimed about tasks. **Differences from the simulator**
(stated in the paper text): llama.cpp quantizes **every** position, with no sinks and no recent window; the simulator
keeps 4 sinks and the last 32 tokens in INT8 for `S3+s4r32`. The cache types are block formats with an f16 scale per
32 elements (`q8_0` 8.5 bit, `q4_0` 4.5 bit), not the simulator's schemes. So the two sets of numbers answer related, not
identical, questions.

## 1. Engine, builds, scorer

- **Engine:** `ggml-org/llama.cpp`, release tag `v1.2.0`, commit `7b923e60af99239b876f33c192b736623ab573cf` (shallow clone in
  `~/tenzo-refs/llama.cpp`, outside the repository). Every run's `meta.json` and every score-file header carries the commit.
- **CPU build:** Release, `-DGGML_NATIVE=ON` (so numbers are tied to the CPU; its model name and ISA flags are in the header).
- **CUDA build (Kaggle T4):** Release, `-DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON -DCMAKE_CUDA_ARCHITECTURES=75`. Without
  `FA_ALL_QUANTS` the mixed K/V types fall back to the CPU, so the log and the timing are checked to show attention on the GPU.
- **Scorer:** `tools/llamacpp_score/` (C++ on `llama.h`, CMake, builds llama.cpp as a subproject). Behaviour fixed here:
  - input: GGUF, ids files, KV type pairs, threads, `n_ubatch`, GPU layers;
  - the ids are fed as given: the BOS (or the window's first id) is part of the window, nothing is tokenized, no special
    token is added, no chat template. A window of n ids scores n−1 tokens (logits at position i → id i+1), exactly like
    `tenzo.kv` (`last_h[:, :-1]` against `inp[:, 1:]`);
  - **flash attention is explicitly enabled for every configuration, `f16/f16` included**, so that configurations differ in
    the cache type only. The scorer stops if the context log does not say `flash_attn = enabled`;
  - one window = one sequence in an emptied cache; `n_ctx` = longest window rounded up to 256; `n_batch = n_ubatch = n_ctx`,
    so a window is one micro-batch (with a smaller `n_ubatch` the result may change in the last digits; it is recorded);
  - logits for every position; log-softmax in **double** over the whole vocabulary of the GGUF (`n_vocab`, padding rows
    included); the header records `n_vocab`, which must equal the HF `lm_head` row count;
  - output: the score-file format of `tenzo.kv` (`# header`, `w <id> <n> <NLL>`, `lp ...`, `%.9f`); the single `#` line
    gets extra `key=value` fields: `engine commit backend type_k type_v wtype fa threads n_ctx n_ubatch n_vocab ngl arch cpu`.
    File names `<k>_<v>_<lang>.txt`.
  - fallback if the C++ does not build: `llama-cpp-python` with the same parameters (the reason would be recorded).
- **Checked in the log and reported:** quantized V works only with flash attention; flash attention stays enabled for
  Gemma-2 (attention logit soft-capping is passed to the flash-attention op). If llama.cpp refuses FA for Gemma-2, a quantized
  V cache is impossible for the pair, and the **fallback pair** is used (section 8).
- **What "K-only" means in the engine** (reported, not a rule): the CPU flash-attention kernel converts the query to the
  dot type of K; the accumulation type for V differs between `f16` and quantized V. The code is read and the finding
  is recorded in the report, because it defines what the `q4_0/f16` and `f16/q4_0` rows isolate.

## 2. Where each check and model runs (and why)

The laptop has 7.7 GB of free disk (rule: keep ≥ 5 GB, nothing is deleted) and ≈ 8–10 GB of available RAM. So:

| Work | Where | Device type |
|---|---|---|
| builds, scorer tests, V1, V3, R1 tails | laptop | CPU |
| Qwen2.5-1.5B, Q8_0 weights (file on disk), V2, grid | laptop | CPU |
| EuroLLM-1.7B, Q8_0 weights (file in `/dev/shm`, RAM-backed, not on disk), V2, grid | laptop | CPU |
| F16-weight runs (V2 with F16, numerical replicate) | laptop `/dev/shm` if RAM allows, else a Kaggle **CPU** kernel (no GPU quota) | CPU |
| 7B and 9B models, pairs, V4 | Kaggle T4 | CUDA (+ one CPU build on Kaggle for V4) |

All arms of one comparison run on one device type, one build, one thread count, one weight type; CPU and CUDA numbers
never share a table row without the label. Every table row names engine, backend, and weight type.

## 3. Data

- **FLORES-32 EN/UK:** the 32 documents of H3, context budget as in H3 (no truncation; longest window 511 scored tokens
  for Qwen). Qwen2.5 uses the committed `flores_qwen_{en,uk}.ids`, EuroLLM the committed `flores_eurollm_{en,uk}.ids`.
  Gemma-2 and its descendants get new ids from the same constructor (`tenzo.kv.data.encode_parallel_windows`, the texts
  are checked against `flores_windows_meta.json`), BOS = 2, no other special token.
- **flores11 (H2, 48 windows) EN/BG** for the Bulgarian pair, built with the H2 construction (`"\n"`-joined sentences,
  BOS prepended, ≤ 1023 scored tokens) and the tokenizer of the Gemma family.
- Raw FLORES text is never committed; ids files are.
- **Same tokenizer in the pairs.** `tokenizer.json` of Gemma-2-9B-IT and BgGPT is byte-identical (lfs sha256 `3f289bc0…`);
  that of MamayLM v0.1 is a different file (`5f7eee61…`) with the identical vocabulary (256 000 entries), identical merges
  (stored as pairs instead of strings), identical normalizer, pre-tokenizer, decoder, added tokens and post-processor
  (checked 2026-12-18 with `json`). The windows' ids are nevertheless **recomputed and compared** for all three (V1).

## 4. KV grid (all with flash attention)

| K | V | bits/element (K, V) | role |
|---|---|---|---|
| f16 | f16 | 16, 16 | base |
| q8_0 | q8_0 | 8.5, 8.5 | P1 |
| q4_0 | q4_0 | 4.5, 4.5 | P2 |
| q4_0 | f16 | 4.5, 16 | P3, K only |
| f16 | q4_0 | 16, 4.5 | P3, V only |
| q4_0 | q8_0 | 4.5, 8.5 | P4, "protect V" |
| q8_0 | q4_0 | 8.5, 4.5 | P4, "protect K" |

Exploratory, no verdict, only if time is left: `q5_1/q5_1`, `iq4_nl/iq4_nl`; one row with Q4_K_M weights ("as people run
it"); flores11 PL/CS/DE on EuroLLM and the pair. KV bytes per token = `n_layer · n_kv_head · head_dim · (bits_K + bits_V) / 8`
from each model's `config.json`.

## 5. Metrics and statistics

All relative to `f16/f16` of **the same engine, model, backend, weight type and thread count**.

- `rel_L = ΣΔNLL_L / ΣNLL_L(base)`, pooled over windows; `R = rel_UK − rel_EN` in percentage points (`rel_BG − rel_EN` for BG);
- `κ_L = ΣNLL_L(base) / ΣNLL_EN(base)`; `φ_L = N_L / N_EN` (scored tokens);
- `ratio_lt4`: matched-difficulty damage ratio on tokens with base NLL < 4, computed with the functions of
  `analyze_matched_difficulty.py` (the same call as `analyze_kvlib_h5_h4b.py`); defined **only if** the EN matched damage
  has a 95% interval above 0; otherwise "undefined" and every rule that needs it is `undefined`;
- KV bytes per token.
- **Bootstrap:** 10 000 resamples of window indices, paired by window (EN and L are parallel windows; the same index set is
  used for every configuration and every model of that corpus), seed 0, a fresh generator per corpus, 95% percentile
  intervals, pooled statistics. **Verdicts use pooled statistics only**; per-window NLL under coarse quantization is
  chaotic (the lesson of the simulator runs) and is never compared.
- Differences (ΔR, κ and ratio_lt4 differences across models) are taken per resample on the same index set.

## 6. Pre-registered rules

Each rule is evaluated **separately for each model** (and each language pair/corpus). Three outcomes: confirmed / refuted
/ inconclusive (`undefined` when a prerequisite fails). No multiplicity correction; all verdicts are reported. The primary
verdict set is UK on FLORES-32; BG on flores11 is a second pre-registered set under the same rules.

- **P1** `q8_0/q8_0`: confirmed if the 95% CI of R lies inside [−0.2, +0.2] pp; refuted if it lies entirely outside that
  interval; else inconclusive.
- **P2** `q4_0/q4_0`: confirmed if the lower CI bound of R > 0; refuted if the upper bound < 0; else inconclusive.
- **P3** ΔR = R(`f16/q4_0`) − R(`q4_0/f16`) (V-only minus K-only), paired bootstrap: confirmed if CI > 0; refuted if CI < 0.
  Caveat: Qwen2.5 has K outliers (bias in QKV), so a quantized K may cost both languages more in absolute terms; the test
  is on R, not on absolute loss.
- **P4** ΔR = R(`q8_0/q4_0`) − R(`q4_0/q8_0`): confirmed if CI > 0 ("`K q4_0 + V q8_0`" is better, i.e. protect V); refuted if CI < 0.
  Both have the same memory (13 bits per K+V element pair).
- **P5 (pairs, `q4_0/q4_0`).** Manipulation condition: κ_UK(Gemma-2-9B-IT) − κ_UK(MamayLM) has CI > 0; if not, "manipulation
  failed" and no verdict. Test: Δ = ratio_lt4_UK(Gemma-IT) − ratio_lt4_UK(MamayLM), paired bootstrap over windows (the ids are
  identical, V1): confirmed if CI > 0; refuted if CI < 0; else inconclusive. The same for BG with BgGPT on flores11
  (κ_BG(Gemma-IT) − κ_BG(BgGPT), ratio_lt4_BG). If ratio_lt4 is undefined for a member, P5 for that language is `undefined`.
  Descriptive crosses (MamayLM on BG, BgGPT on UK) carry no verdict.
- **Numerical replicate** (descriptive; does not decide). One small model, configurations `f16/f16`, `q4_0/q4_0`, `q4_0/f16`,
  `f16/q4_0`, `q4_0/q8_0`, `q8_0/q4_0`, with **F16 weights** instead of Q8_0. P2, P3, P4 are evaluated on it next to
  the main verdicts; if they differ, the verdict is called **unstable**. Also reported: whether the thread count changes
  anything on the CPU (V3).

## 7. Validation (before the grid; any failure stops the grid for that model)

Pass rules are on **pooled** ratios; the per-window figures are guidelines to read, not gates, except where stated.

- **V1 Tokenization (every GGUF used).** For every window of every language: (a) the ids detokenized with the GGUF vocabulary give
  the text that the HF tokenizer gives for the same ids (exact, and exact after removing one leading space; both reported);
  (b) `llama_tokenize(window text)` equals the HF ids without the BOS (`add_special=false`). A mismatch in (b) is documented
  (count of windows and tokens) and does not stop anything, because windows are always given as ids. A mismatch in (a)
  means the GGUF vocabulary is not the HF one: **stop**. `n_vocab` of the GGUF equals the HF `lm_head` rows. In the pair,
  ids(Gemma-IT) = ids(MamayLM) = ids(BgGPT), each pair checked on every window.
- **V2 Base against HF.** Qwen2.5-1.5B and EuroLLM-1.7B, `f16/f16`, CPU, windows 0–3 EN and UK, against the `tenzo.kv` `fp32`
  regime. Pass: pooled NLL ratio (llama.cpp / HF) per language in **[0.998, 1.002]** for F16 weights and in **[0.99, 1.01]**
  for Q8_0 weights; guideline: window |ΔNLL| ≤ 0.01 nat (F16 weights), and a window above 0.1 nat triggers a search
  for a BOS / offset / scored-token bug before anything else.
  - *Qwen reference:* the committed `results/2026-12-18_kvlib/h5/scores/qwen2.5-1.5b/fp_{en,uk}.txt` (T4, `fp32`, fp64
    log-softmax, same ids), because an HF `fp32` run of a 1.5B model (≈ 6.2 GB of weights) does not fit the laptop's RAM
    rule. Justification: the committed GPU↔CPU base parity (K3 after A1) is |ΔNLL window| ≤ 3.5·10⁻⁴ nat, far inside 0.01.
    If the laptop has the memory at some point, a CPU `fp32` run replaces it and is reported next to it.
  - *EuroLLM reference:* an HF `fp32` run from the local copy when `MemAvailable ≥ 10 GiB` (`MemoryMax=8G`), CPU, windows 0–3,
    base only. If that never happens before the EuroLLM grid is due, EuroLLM's V2 is judged against the committed
    `legacy` scores (bf16 activations; looser, rule [0.99, 1.01]) and **every EuroLLM number carries the label "V2 loose"**.
  - If V2 fails: stop; diagnose with an F32-weight GGUF on a Kaggle CPU kernel, a different BOS, and the scored-token offset.
- **V3 Determinism.** One quantized configuration (`q4_0/q4_0`) repeated on the same machine with the same parameters, windows 0–7
  EN and UK: **byte-identical** score files on CPU. A repeat with a different thread count (1 against 6) is also compared and
  the outcome reported (expected identical, because each dot product is computed by one thread; stated as an expectation,
  not assumed). On CUDA: identical, or per-window |ΔNLL| ≤ 0.01 nat and pooled ratio in [0.999, 1.001].
- **V4 (Kaggle).** Gemma-2-9B-IT, Q8_0: CUDA `f16/f16` against the CPU build on the same Kaggle machine, windows 0–1 EN and UK:
  pooled ratio in **[0.99, 1.01]** per language; the log must show attention (the flash-attention op) on the GPU buffer, and the
  timing must be GPU-like. The CUDA numbers are not claimed to equal CPU numbers beyond the measured difference. Descriptive in
  the same run: `q4_0/q4_0` CUDA against CPU.

**No llama.cpp number is reported as a result if the V2 of its model has not passed.**

## 8. Models, weights and contingencies

- **Small, laptop CPU:** `Qwen/Qwen2.5-1.5B` (local copy), `utter-project/EuroLLM-1.7B` (local copy; gated on the Hub, so no
  Kaggle), weights Q8_0 (F16 for V2 and the replicate where possible). `HuggingFaceTB/SmolLM2-1.7B`: exploratory.
- **Pair and 7B, Kaggle T4:** `Qwen/Qwen2.5-7B` (not gated), `google/gemma-2-9b-it` via `unsloth/gemma-2-9b-it` (not gated;
  the four safetensors shards have lfs sha256 equal to google's, rechecked 2026-12-18: `a0d4eb4f…`, `712a589c…`,
  `5a9f84eb…`, `3349b496…`; if they differ at download time, Gemma is not used), `INSAIT-Institute/MamayLM-Gemma-2-9B-IT-v0.1`,
  `INSAIT-Institute/BgGPT-Gemma-2-9B-IT-v1.0` (not gated). The Gemma licence applies to the copy; the owner accepts it.
- **Weights in the pair: Q8_0 for all three, converted by the same commit of `convert_hf_to_gguf.py`.** MamayLM's repository has
  no `tokenizer.model` (the converter's Gemma path wants it); the Gemma-IT `tokenizer.model` is placed next to the MamayLM weights
  in the staging directory, which is justified by the semantic identity of the tokenizers above and is recorded; V1 checks the
  result. Audit after conversion: per-tensor types identical in all three GGUFs (`gguf-dump`); differences are reported.
  Fallback if conversion fails: the official GGUF Q8_0 of INSAIT and `bartowski/gemma-2-9b-it-GGUF`, same audit.
- **Fallback pair** (only if Gemma-2 gives no quantized V under flash attention, or the models are unavailable): MamayLM v1.0 on
  Gemma-3-12B against Gemma-3-12B, same rules. If that is unavailable too, it is recorded and no other pair is invented.
- **Tokens:** no Hugging Face token is used tonight and the Kaggle Secret is not touched.

## 9. Reporting

`results/2026-12-19_realkv/`: this plan, `scores/<model>.<backend>.<wtype>/<k>_<v>_<lang>.txt`, `meta.json` per run,
`verdict.json`, `table_realkv.csv`, the figure script and the figure "KV bytes per token against R" built from the CSV.
`REALKV_REPORT.md` is updated after every block. Not claimed: any llama.cpp number without a passed V2; verdicts outside these
rules, on incomplete data, or from per-window comparisons; "q4_0 harms Ukrainian" when the CI of R contains 0; competence as a
cause outside pairs with an identical tokenizer; CUDA numbers equal to CPU ones beyond the measured tolerance; anything about
tasks.

---

# Amendment A1 (before any CUDA score; the first Kaggle build attempt failed at configure, no score exists)

- **Why.** In llama.cpp `v1.2.0` the option `GGML_CUDA_FA_ALL_QUANTS=ON` is deprecated and means "all 64 K-V type combinations,
  bf16 and f8 included"; the option that replaces it is `GGML_CUDA_FA_QUANTS=<list of K-V pairs | all>` (`f16-f16` is always
  built). The build kernel fails at configure on the Kaggle image (CUDA 13.0, CMake 3.31): `CUDA::cuda_driver` is not found.
- **Change.** The CUDA build uses `-DGGML_CUDA_FA_QUANTS=f16-f16,q8_0-q8_0,q4_0-q4_0,q4_0-f16,f16-q4_0,q4_0-q8_0,q8_0-q4_0,q5_1-q5_1`
  (the seven pre-registered pairs and the exploratory q5_1), so that every configuration of the plan has a GPU flash-attention
  kernel (the intent of `FA_ALL_QUANTS`); `iq4_nl` has no CUDA flash-attention kernel and stays CPU-only exploratory. Each run checks
  from the log and from the timing that attention is on the GPU. `GGML_CUDA_NCCL=OFF` (one GPU per process). The configure step
  retries with the located `libcuda`, and as a last resort with `GGML_CUDA_NO_VMM=ON` (changes the memory-pool strategy only); the
  attempt that worked is recorded in `build_meta.json`.
- **CPU part of the CUDA build.** `GGML_NATIVE=OFF` with AVX2, FMA, F16C, BMI2 (a Kaggle host may differ from the build host). The
  CPU arm of V4 and V3-on-CUDA is the same binary started with `CUDA_VISIBLE_DEVICES` empty, so that no operation is offloaded.
  Its numbers are labelled `cpu-avx2-kaggle` and are not mixed with the laptop's `-march=native` numbers.

---

# Amendment A2 (18.12 evening; written after the Kaggle `pair` kernel scored the 7-9B models, before any HF-reference score of these models exists)

- **Why.** Section 7 defines V2 (base against HF) for the two small models only, and V4 (CUDA against CPU) for Gemma-2-9B-IT only.
  The scores of MamayLM, BgGPT, Gemma-2-9B-IT and Qwen2.5-7B (CUDA, T4, Q8_0 weights) were produced with V1 (vocabulary), the
  identical GGUF tensor signature of the three Gemma models, and V4 for Gemma-2-9B-IT; none of the four has a base-against-HF check,
  and Qwen2.5-7B has no V4 either. The sentence "no llama.cpp number is reported as a result if the V2 of its model has not passed"
  therefore has no test for them. The scores exist; the amendment fixes the test they must pass before any of their numbers is
  reported as a result. It cannot change a rule of section 6, and it adds no configuration.
- **V2-HF for the four Kaggle models.** `fp` of the simulator in the `legacy` regime (bf16 weights; the fp32 regime of a 9B model
  needs 37 GB and does not fit the 31 GB RAM of a Kaggle CPU kernel, nor the 2x15 GB of the GPUs), CPU, the model's own ids files
  (FLORES-32 EN and UK, windows 0-3; for the three Gemma models also the flores11 BG windows 0-3). Pass: the pooled NLL ratio
  llama.cpp CUDA `f16/f16` (the committed scores of the `pair` kernel) over HF, per language, in **[0.99, 1.01]** (the loose
  rule, as for Q8_0 weights, because the reference regime is `legacy`). The rows of a model that fails are kept in the repository
  and labelled "V2 failed"; they are not reported as results.
- **Cost.** A Kaggle CPU kernel (no GPU quota). Nothing else changes: the grid, the rules P1-P5 and the statistics are those of
  sections 4-6.
- **Already observed when this was written** (so that the order of events is on record): the grid of the Kaggle pair kernel
  finished (all models, all 7 configurations + q5_1), V1 passed for all four models, V4 passed for Gemma-2-9B-IT
  (pooled ratios 0.99994 EN, 1.00084 UK), and the preview of the analysis shows, for **both Qwen2.5 models**, a collapse of the
  quality with a q4_0 K cache (+140-150 % NLL on EN); this is what the plan's rules will evaluate, and the reason for this
  amendment is not that result but the missing test described above.

# Amendment A3 (18.12 evening; written before any Q4_K_M-weight score exists)

- **What.** The "Q4_K_M row" of the task's R8: Qwen2.5-1.5B with **Q4_K_M weights** (the weight type most used in practice) on the
  same 7 KV configurations, FLORES-32 EN/UK windows, llama.cpp commit and scorer as the main grid. **Exploratory.** Where: a
  Kaggle CPU kernel (no GPU quota): `convert_hf_to_gguf.py --outtype f16`, then `llama-quantize` Q4_K_M built from the same pinned
  llama.cpp commit, then the scorer with `--wtype Q4_K_M --backend cpu --threads 4`. The model's own ids files, as in section 3.
- **Why.** Every number of the grid has Q8_0 (or F16) weights, which are almost lossless. Whether the K-cache and V-cache
  effects measured there persist when the weights themselves are 4-bit is a question about the practical recommendation, not a
  hypothesis P1-P5.
- **Rules.** No new rule. The statistics of section 5 are computed (rel loss per language, R, paired bootstrap over windows) and the
  rules P1-P4 of section 6 are evaluated by the same script, but **the verdicts of this row are exploratory: they are labelled as
  such, are not counted among the confirmations/refutations of the main grid, and are not part of the replicate check.** V2 does
  not apply (Q4_K_M weights are lossy by design and there is no reference to be within 1% of); V1 (vocabulary) is run, and the
  GGUF tensor-type audit is recorded. Nothing else changes.
- **Already observed when this was written:** the Qwen2.5-1.5B Q8_0 and F16 grids are complete and show a collapse with any
  `q4_0` K cache; the point of this row is to see whether the same holds with 4-bit weights, not to re-test it.

# Amendment A4 (18.12 ≈ 19:30 EET; written AFTER the V2-HF result of A2 is known; the rule of A2 is not changed)

- **What was observed (A2, committed).** V2-HF passes for Gemma-2-9B-IT, MamayLM and BgGPT (pooled ratios 0.9992-1.0018) and
  **fails for Qwen2.5-7B: 0.954 (EN) and 0.963 (UK)**, llama.cpp CUDA `f16/f16` Q8_0 over HF `legacy`; the NLL of llama.cpp is lower
  in every one of the 8 windows (by 12-52 nats of about 500-1700). By the rule of A2 the Qwen2.5-7B rows are **"V2 failed"**
  (`validation/v2_status.json`) and are not reported as results. That stays: nothing below turns it into a pass.
- **Hypothesis (not a result).** The `legacy` reference keeps the residual stream and every activation in bf16; Qwen2.5-7B is known
  for a few activation channels of very large magnitude, which bf16 (8 bits of mantissa) rounds coarsely; llama.cpp keeps its
  activations in fp32. Under this reading the reference, not llama.cpp, is the less precise side. The Qwen2.5-1.5B V2 (T4 `fp32`
  reference, 0.99974/1.00149 with Q8_0 weights, 0.99992/0.99996 with F16 weights) agrees with llama.cpp and does not have this issue.
- **Diagnostic, exploratory (a Kaggle CPU kernel, no GPU quota).** A new regime `legacy32` of `HFRunner` (weights bf16 in memory and
  cast to fp32 per call, as in `legacy`; embeddings, norms and all activations fp32; log-softmax fp32): the same computation as the
  `fp32` regime on bf16-valued weights, but a 7B model fits in ~17 GB of RAM instead of 31 GB. The tiny-model test shows `legacy32`
  equal to `fp32` to 1.5e-5 per token and `legacy` 2.6e-3 to 4.8e-3 away. It is run on the same windows (0-3, EN and UK, FLORES-32
  Qwen ids) of Qwen2.5-7B, and compared to the committed llama.cpp CUDA `f16/f16` with the same interval [0.99, 1.01].
- **How the outcome is used.** Both numbers are reported side by side. The status in `v2_status.json` stays `failed` (the planned
  reference); the diagnostic is recorded in a separate field. Whether the Qwen2.5-7B rows may be treated as results after a pass
  of the diagnostic is **the owner's decision**, because the diagnostic reference was chosen after the failure. A fail of the
  diagnostic too would mean the llama.cpp CUDA numbers of this model are not reliable and the next step is the CPU backend of the
  same model (a V4 for Qwen2.5-7B), which is then another amendment.

# Amendment A5 (18.12 ≈ 20:45 EET; written before any `iq4_nl` score exists)

- **What.** Section 4 already lists `iq4_nl/iq4_nl` as exploratory ("only if time is left", no verdict). This amendment fixes the
  exact configurations, the place and the labelling. Qwen2.5-1.5B (name `qwen2.5-1.5b-iq4nl`, so that the directory of the main grid
  is not shared), **Q8_0 weights** converted straight from the HF checkpoint by the pinned commit (the weight type of the main
  grid), FLORES-32 EN/UK windows, llama.cpp CPU backend on a **Kaggle CPU kernel** (no GPU quota; `iq4_nl` has no CUDA
  flash-attention kernel), 4 threads. KV configurations: `f16/f16` (the base of this kernel; it also repeats the base of the main
  grid on another CPU), `iq4_nl/iq4_nl`, `iq4_nl/f16` (K only), `f16/iq4_nl` (V only), `iq4_nl/q8_0` (V protected), `q8_0/iq4_nl`
  (K protected). Bits for the memory axis: `iq4_nl` 4.5 (same 32-element block and the same bytes as `q4_0`).
- **Why.** `q4_0` is a uniform 4-bit grid per 32-element block; `iq4_nl` is a non-uniform 4-bit grid with the same block and the
  same memory. It bears on the headline of this report (a `q4_0` K cache collapses Qwen2.5): whether a non-uniform grid of equal
  size avoids it. It is a question about the type, not a hypothesis P1-P5.
- **Rules.** None. The statistics of section 5 (relative loss per language, R, paired bootstrap over windows) are computed; the
  rules P1-P4 of section 6 are not defined for this run (their `q8_0/q8_0`, `q4_0/*` configurations are absent), so no verdict is
  produced; V2 does not apply (`n/a-exploratory`); V1 and the tensor audit are run. Nothing in the main grid changes.
- **Already observed when this was written:** the collapse with a `q4_0` K cache on Qwen2.5-1.5B (Q8_0, F16 and Q4_K_M weights) and on
  Qwen2.5-7B; `q5_1` K on Qwen2.5-7B also degrades (+39 % EN, +93 % UK).

# Amendment A6 (19.12 00:57 EET, committed 00:58, before the kernel started at ≈ 01:00; written AFTER the V2-HF failure (A2) and the A4 diagnostic of Qwen2.5-7B are known; before any CPU-backend score of this model exists)

- **Where this comes from.** Task T54, block B0 (`results/2026-12-19_ggmlbridge/`): the owner asked for a breakdown of the V2 failure of
  Qwen2.5-7B. B0 is an analysis of the committed files (script `scripts/ggmlbridge_b0.py`, outputs under
  `results/2026-12-19_ggmlbridge/b0/`); it is post hoc and descriptive and changes no status in `validation/v2_status.json`.
  This amendment covers the one measurement B0 needs that does not exist yet.
- **What.** V4 for Qwen2.5-7B (section 7 defines V4 for Gemma-2-9B-IT only; A2 noted that Qwen2.5-7B has none). Qwen2.5-7B, **Q8_0 weights
  converted straight from the HF checkpoint by the pinned commit, exactly as in the `pair` kernel** (the tensor signature is compared with
  the committed audit of the `pair` kernel), the **CPU backend** of the pinned llama.cpp (`GGML_NATIVE=ON`, 4 threads, flash attention
  forced as everywhere) on a **Kaggle CPU kernel** (no GPU quota), FLORES-32 EN and UK, windows 0-3, the model's own ids file.
  Configurations: `f16/f16` (the V4 test), and descriptively `q4_0/q4_0`, `q4_0/f16`, `f16/q4_0` (whether the K-cache collapse of the
  CUDA grid is also there on the CPU backend).
- **Rule.** V4 as in section 7: the pooled NLL ratio CPU / CUDA `f16/f16` per language in **[0.99, 1.01]**, CUDA = the committed scores of the
  `pair` kernel on the same windows. Differences from the Gemma V4: the two backends did not run on the same machine (the CUDA run was on a
  GPU kernel, this one is a CPU kernel; the CPU matrix kernels depend on the host ISA, which the score header records) and the windows are
  0-3 instead of 0-1. Descriptive, no gate: the same ratio for the three quantized configurations (pooled over four windows, so no
  interval), and the same CPU `f16/f16` against the HF `legacy` and `legacy32` references of the same windows.
- **How the outcome is used.** It goes into the report as the V4 of Qwen2.5-7B. A pass says that the CUDA numbers of this model are not a
  property of the CUDA kernels; it does not change `v2_status.json` (the V2 status of the 7B rows stays `failed`, the A4 field stays as it
  is; the decision on counting these rows is the owner's). A fail would mean that the CUDA scores of this model are not reliable.
- **Cost.** A Kaggle CPU kernel; 0 GPU hours.
