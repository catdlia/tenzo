# T54 bridge — pre-registration: the `ggml` scheme of `tenzo.kv`, gate W1, ablations A-F, rules M1-M3

Written 19.12 (night session), **before any score of a `ggml:*` scheme exists**. Branch `claude/2026-12-19-ggmlbridge`. Amendments go to the end of
this file as separate commits made before the data they concern; one made after a known failure says so.

**Already observed when this was written** (so that the order of events is on record): the whole T53 grid of llama.cpp (`results/2026-12-19_realkv/`):
a `q4_0` **K** cache collapses Qwen2.5-1.5B (Q8_0, F16 and Q4_K_M weights: +138 % / +139 % NLL on EN, +179 % on UK) and Qwen2.5-7B, a `q4_0` **V**
cache costs ≤ 0.3 %, and Gemma-2-9B-IT, MamayLM, BgGPT and EuroLLM-1.7B lose ≤ 0.4 % with `q4_0/q4_0`. The simulator results of earlier sessions use
other quantizers (ternary S1-S3, uniform asymmetric INT4 S9), not the ggml formats. B0 (`b0/`) is also known. No simulator score of a ggml format exists.

## 0. What this bridge tests, and what it does not

Question: is the difference between the simulator (`tenzo.kv`, schemes of tenzo) and the real engine (llama.cpp, T53) caused by the **quantization
format** of the cache, and which factor of that format produces the K collapse of Qwen2.5? Method: reproduce the cache storage of llama.cpp
(`q4_0`, `q8_0`, `f16`) as new schemes of `tenzo.kv`, check them against the engine (gate **W1**), and only then change one factor at a time.

**Reproduced by the scheme:** the block format (32 elements, fp16 scale, the rounding of the scale, the code computation, the rounding mode), the
axis of the blocks, the storage of the f16 side, the position of the quantization in the model (K after RoPE, after the bias), and — for the engine
path that the T53 scorer takes on the CPU — attention in fp32 over the dequantized K and V (section 1, items 6-7).

**Not reproduced (stated so that nothing is claimed about it):** the weight format of the engine (Q8_0 / F16 weights and the Q8_0 quantization of the
activations in the matrix products of the Q8_0 runs; the simulator runs bf16-valued weights with fp32 activations), the summation order of every
kernel, the RoPE routine (ggml computes cos/sin in fp32 from its own frequency table), the online softmax of the flash-attention kernel, **the CUDA
flash-attention kernels** (used by the 7-9B rows of T53; they quantize Q to q8_1 and use integer dot products; nothing of the bridge applies to
them) and the CPU `one_chunk` path (used by ggml only when a micro-batch has fewer than 64 query tokens; the shortest window of the ids files is 147
tokens, so the scorer never takes it; if it did, Q would be quantized to `q8_0` for a quantized K).

## 1. What the pinned code does (llama.cpp tag v1.2.0, commit `7b923e60af99239b876f33c192b736623ab573cf`, clone `~/tenzo-refs/llama.cpp`)

Paths are relative to the clone; line numbers are those of the pin.

1. **q4_0 block** — `ggml/src/ggml-common.h:197-202`: `{ ggml_half d; uint8_t qs[16]; }`, 32 elements, 18 bytes, 4.5 bits/element. Quantization is
   `quantize_row_q4_0_ref` (`ggml/src/ggml-quants.c:110`), which the CPU table uses unchanged (`ggml/src/ggml-cpu/quants.c:38`: `quantize_row_q4_0`
   calls `_ref`): scan the 32 values; `amax` and `max` are those of the **first** element with the largest absolute value, `max` keeps its **sign**
   (strict `<`); `d = max / -8` in fp32; `id = d ? 1/d : 0` in fp32; `d` is stored as fp16 (`GGML_FP32_TO_FP16`); code
   `q = MIN(15, (int8_t)(x*id + 8.5f))` (fp32 multiply, then fp32 add, truncation; the argument is ≥ 0.5, so truncation is a floor), element `j` and
   `j+16` share a byte. Dequantization (`ggml-quants.c:462`): `(q - 8) * fp16_to_fp32(d)`. The grid is therefore `{-8..7} * d` with `d` of the sign
   opposite to the largest-magnitude element: the largest element is represented exactly (up to the fp16 rounding of `d`), the opposite tail is clipped at
   `+7 d` when it exceeds 7/8 of that magnitude. `ggml-quants.c` is compiled with `-O3` only (`compile_commands.json` of the wrapper build; no `-march=native`, so no FMA contraction of the multiply-add), while
   `ggml-cpu/arch/x86/quants.c` (the q8_0 routine below) is compiled with `-march=native`.
2. **q8_0 block** — `ggml-common.h:254`, `{ half d; int8_t qs[32]; }`, 34 bytes, 8.5 bits/element. The reference is `quantize_row_q8_0_ref`
   (`ggml-quants.c:273`: `d = amax/127`, `id = 1/d`, `roundf`, i.e. half away from zero) but the CPU table entry on x86 is the AVX routine
   (`ggml/src/ggml-cpu/arch/x86/quants.c:302`): `d = max/127.f` (stored as fp16), `id = max != 0 ? 127.f/max : 0` (**not** `1/d`), product in fp32,
   `_mm256_round_ps(.., _MM_ROUND_NEAREST)` (half to **even**). The two can differ by one code at exact ties and 1-ulp differences of `id`; the scheme
   implements the AVX routine (the one that stores the cache), and the unit test compares with the real `cpu` and `ref` routines and reports both.
3. **f16** — `ggml_set_rows` into an F16 cache converts fp32 to fp16 (round to nearest even); the scheme rounds through `torch.float16`.
4. **Where the cache is written and with what** — `src/llama-kv-cache.cpp:1497` (`cpy_k`) and `:1532` (`cpy_v`) call `ggml_set_rows`; on the CPU
   `ggml_compute_forward_set_rows_impl` (`ggml/src/ggml-cpu/ops.cpp:5660`) calls `ggml_get_type_traits_cpu(dst->type)->from_float` on each fp32 row
   of `n_embd_gqa = n_head_kv * head_dim` values. **Block axis:** blocks are consecutive runs of 32 along that row, i.e. **inside one head along
   the channel dimension** (head_dim = 64, 128 are multiples of 32), for K and for V alike. With flash attention the V cache is **not transposed**
   (`cpy_v`, the `!v_trans` branch), so V is blocked along channels per token, not along tokens (without FA it would be along tokens; FA is forced in
   every T53 run).
5. **K is stored after the bias and after RoPE** — the K bias is added in `build_qkv` (`src/llama-graph.cpp:2172`), then `build_rope`
   (`src/models/qwen2.cpp:79-80`, `Qcur = build_rope(...); Kcur = build_rope(...)`), then `build_attn` writes the cache
   (`llama-graph.cpp:3583`). V gets its bias in the same function (`wv_b`) and no RoPE. The simulator hook receives post-RoPE K and V too
   (`python/tenzo/kv/attention.py`), so **a K quantized after RoPE needs no new hook; "K before RoPE" (ablation D) does**.
6. **CPU attention over the cache in the T53 scorer** — `ggml_compute_forward_flash_attn_ext_f16` (`ops.cpp:9573`) chooses the tiled kernel
   (`ggml_compute_forward_flash_attn_ext_tiled`, `ops.cpp:9171`) when `q` is fp32, K and V have a `to_float` and the micro-batch has at least
   `GGML_FA_TILE_Q = 64` query tokens (`ggml-cpu/common.h:9`; `ops.cpp:9689`). In that kernel **K and V tiles are converted to fp32** (`k_to_float`,
   `v_to_float`), **Q stays fp32**, and the products, softmax and accumulation are fp32. All windows have ≥ 147 tokens (Qwen EN 147-250, UK 411-512;
   EuroLLM EN 152-261, UK 247-344) and `n_ubatch = n_ctx`, so every layer of every window takes the tiled kernel. (The `one_chunk` kernel,
   `ops.cpp:8938`, converts Q to the `vec_dot_type` of K at `:9056`; not taken.) The attention of the simulator (`attention.py`) is: K̂, V̂ fp32,
   `scores = Q K̂ᵀ * scale`, fp32 softmax, `P V̂`; this is the same arithmetic up to summation order.
7. **Channel order of K.** `LLM_ARCH_QWEN2` uses `LLAMA_ROPE_TYPE_NEOX` (`src/llama-model.cpp:3946` → `:4021`) and the converter does **not** permute
   its `k_proj` rows: the cache has the HF channel order, and the blocks are the HF channels `[0,32)`, `[32,64)`, ... of each head.
   `LLM_ARCH_LLAMA` (EuroLLM is a `LlamaForCausalLM`, `num_key_value_heads = 8`, head_dim 128) uses `LLAMA_ROPE_TYPE_NORM` (`llama-model.cpp:3870` →
   `:3921`) and `conversion/llama.py` permutes the rows of `q_proj` and `k_proj` (`permute`, `:177`; applied at `:273-277`; `undo_permute = True`,
   `:35`) from the HF half-split layout to interleaved pairs: new channel `2i` = HF channel `i`, new channel `2i+1` = HF channel `i + head_dim/2`.
   **The 32-element blocks of the EuroLLM K cache therefore contain the HF channels `{16b+i, 16b+i+64 : i < 16}`, not 32 consecutive HF channels.**
   V is not permuted. The scheme has the flag `norm` for this order.
8. **Q is not quantized** on the path of item 6, and the logits/softmax are fp32; there is no other KV-related rounding between the cache and the
   attention output.

## 2. The schemes (new code, new module; nothing existing is edited except an additive branch)

New module `python/tenzo/kv/ggml_quant.py` registers, with the existing `schemes.register()`, the names

    ggml:<K>:<V>[:flag...]      K, V in {f16, q8_0, q4_0};  flags (any subset, in this order): rot, prerope, norm
    cmp:uint4:f16               comparator (ablation F): K INT4 asymmetric min-max, groups of 32 (the quantizer of S9), V f16 (rounded through fp16)

with the primitives of section 1 (`ggml_q4_0`, `ggml_q8_0`, `ggml_f16`, in fp32, groups of 32 on the last dimension, scale rounded through fp16, ties
and edge cases as in the C code) and the hook `hook(k, v, layer) -> (k_hat, v_hat)` of `tenzo.kv.schemes`:

- `K`, `V`: the storage type of that side (`f16` = round through fp16, **not** identity);
- `rot`: K only. `K̂ = Q(K R) Rᵀ` with the randomized Hadamard `R` of S3 (`schemes.rotated`, seed 0, d = head_dim; a power of two for all three models);
- `norm`: K only. Channels are permuted to the llama.cpp NORM order (section 1, item 7) before blocking and permuted back after. With `rot` the
  permutation is not applied (the rotation mixes all channels of the head and the blocks of rotated coordinates are exchangeable);
- `prerope`: K only; K is quantized **before RoPE** (after the bias) by a forward hook on `k_proj` (an additive branch of `HFRunner.set_scheme`); the
  attention hook then leaves K unchanged. The grouping is that of the stored layout (`norm` flag applies as above).

Existing schemes are not changed: **rule 4** is the byte-equality of `results/2026-12-19_ggmlbridge/rule4/before_{legacy32,legacy}/` (taken at
`7ff41cc`, before any edit of `python/tenzo/kv`) with the same command run after the edits (script `scripts/ggmlbridge_rule4_check.py`), recorded in
the report.

## 3. Unit test T0 (before any model run)

`python/tests/test_ggml_quant.py` + `tools/ggml_quant_ref` (a wrapper that calls the real ggml of the pin: `ggml_get_type_traits_cpu(t)->from_float`
(path `cpu`, what `set_rows` calls) and `ggml_get_type_traits(t)->from_float_ref` (path `ref`), then `to_float`; built with `GGML_NATIVE=ON` in
`~/tenzo-refs/ggml-quant-ref-build`). Inputs: float32 arrays of at least 2 000 000 elements in each of: standard normal; Student-t (2 d.o.f.); a
Qwen-like pattern (a few channels per 128-block scaled by 30-300); all-zero blocks; constant blocks; blocks whose largest element is positive and ones
whose largest is negative; ties of the maximum; values on exact `.5` code boundaries; tiny values with sub-normal fp16 scales. **T0 passes** iff, for `q4_0` against `cpu` and `ref`, and for `q8_0` against `cpu`, the dequantized arrays are **bit-identical**
on every input; `q8_0` against `ref` and the rate of any difference are reported (expected: differences only at ties). Any mismatch of `q4_0` or of
`q8_0`/`cpu` stops the bridge: nothing else is run until it is understood. `f16` is checked against `ggml_fp32_to_fp16`.

## 4. Gate W1: does the simulator scheme reproduce the engine?

**Engines compared and what is fixed (rule 2 of the task: one device and one regime within a comparison).**

| side | engine | backend | weights | regime | device |
|---|---|---|---|---|---|
| engine | llama.cpp `7b923e6`, FA forced, tiled kernel | CPU | **F16** (Qwen2.5-1.5B, primary), Q8_0 (Qwen2.5-1.5B and EuroLLM-1.7B) | fp32 activations, the engine's own | Kaggle CPU kernel (F16 set), laptop CPU (Q8_0 sets); committed in T53 |
| simulator | `tenzo.kv` `HFRunner`, `ggml:*` schemes | CPU | bf16-valued weights | `legacy32` (fp32 activations; B0 showed `legacy` itself has 0.5-5 % base error for Qwen, so it is never used here) | Kaggle CPU kernel, one kernel per model, all schemes of a model in the same kernel |

Each side is compared with **its own** `f16/f16` base (`ggml:f16:f16` for the simulator). The simulator also runs `fp` (no f16 rounding) once, to report how
much the f16 storage of the base moves anything.

**Cells.** Models Qwen2.5-1.5B (`qwen2.5-1.5b.cpu.f16`, `qwen2.5-1.5b.cpu.q8_0` from T53) and EuroLLM-1.7B (`eurollm-1.7b.cpu.q8_0`); configurations
`q4_0/f16`, `f16/q4_0`, `q4_0/q4_0`, `q8_0/q8_0` (K/V); languages EN and UK; windows 0-31 of FLORES-32 (the ids files of T53). EuroLLM simulator schemes
carry the flag `norm` on K (they are the same names plus `:norm`). For each cell: `rho = sum NLL(config) / sum NLL(base)` pooled over the 32 windows,
`delta = ln rho_sim - ln rho_engine`.

**Tolerance (fixed here, before data; derived from measured disagreements).**
- T53 V2: the largest pooled base disagreement between llama.cpp and an HF reference that passed is `|ln ratio| = 0.00175` (EuroLLM UK); F16 weights
  0.00008.
- T53 weight-type replicate (Qwen2.5-1.5B, the four configurations above, EN and UK, **same engine, same windows, only Q8_0 → F16 weights**):
  `|delta ln rho|` is at most `0.00111` in the cells whose engine `rel_L` is below 10 % and at most **`0.00971`** (q4_0/q4_0, EN) in the collapsed cells
  (from `table_realkv.csv`).
- Chaos (R1.1 of T53): ≤ 0.001 in log units for a 1e-6 relative perturbation.
- Tolerance = twice the largest measured replicate difference of its class: **`tau = 0.005`** for cells whose engine `rel_L` < 10 % (twice 0.00111 plus the
  V2 base disagreement, rounded up), **`tau = 0.02`** for cells whose engine `rel_L` ≥ 10 % (twice 0.00971). The factor 2 is a judgement made here.

**W1 passes for a model** iff all 8 cells of that model (4 configurations x 2 languages) have `|delta| <= tau` against the **primary** engine set of
that model (Qwen2.5-1.5B: the F16-weight set; EuroLLM: its Q8_0 set); the Q8_0 set of Qwen2.5-1.5B is also reported against the same `tau`, without
effect on the verdict. The paired bootstrap interval of `delta` (windows resampled together in both engines, 10 000, seed 0, 95 %, the index set of
`scripts/analyze_realkv.py`) is reported. **W1 passes** iff it passes for Qwen2.5-1.5B **and** EuroLLM-1.7B. A model for which it fails keeps only
diagnostic rows (section 7); no statement about a mechanism is made from its rows, and the ablations run only for models whose W1 passed (Qwen2.5-0.5B has no
llama.cpp data in T53, so its simulator rows are labelled "W1 not run for this model" and are used only where a rule says so).

## 5. Ablations (only after W1 has passed for the model; one factor at a time)

Models: Qwen2.5-0.5B, Qwen2.5-1.5B, EuroLLM-1.7B (OLMo-2-1B only if time is left after the three; an amendment before its data). Simulator, `legacy32`,
CPU, FLORES-32 EN/UK windows 0-31 with the model's ids, base `ggml:f16:f16`. `rel`, `R = rel_UK - rel_EN`, and CIs as in T53
(`scripts/analyze_realkv.py`: pooled, paired bootstrap over windows, 10 000, seed 0, 95 %). The suffix `:norm` is added on K of EuroLLM everywhere.

| id | scheme(s) | factor |
|---|---|---|
| A | `ggml:q4_0:f16` | the engine's `q4_0` on K, V in f16: does the simulator reproduce the K collapse? (= the W1 cell) |
| B | `ggml:q4_0:f16:rot` | A + the Hadamard rotation of S3 before quantization |
| C | `KV8:S2`, `KV8:S3` | the existing ternary quantizer on K (V INT8, harmless, the same in both): without and with the rotation (S2 / S3) |
| D | `ggml:q4_0:f16:prerope` | A with K quantized before RoPE |
| E | `ggml:f16:q4_0`, `ggml:q4_0:q4_0`, `ggml:q8_0:q8_0`, `ggml:q8_0:f16` | V only; both; 8-bit on both; 8-bit on K |
| F | `cmp:uint4:f16` | grid shape: INT4 asymmetric min-max (S9's quantizer) in place of q4_0's absmax-symmetric grid, same block, same bits (4 + fp16 scale and zero) |

Plus `fp` and `ggml:f16:f16` for every model. 12 schemes per model.

## 6. Rules (pooled, paired bootstrap; numbers fixed here)

"**Collapse**" of a row: the lower end of the 95 % interval of `rel_EN` is above **+10 pp** (the T53 values are 138 % for Qwen2.5-1.5B and 0.1 % elsewhere, so
the threshold sits in a gap of three orders of magnitude). "**Does not collapse**": the upper end of the interval of `rel_EN` and of `rel_UK` is below +10 pp.
Collapse of a model is judged on `rel_EN` and, separately, on `rel_UK`; where they differ the row is "mixed" and the rule using it is inconclusive.

- **M1 (the K collapse of Qwen disappears with the rotation).** For each Qwen model with W1 passed (Qwen2.5-1.5B) and the simulator-only Qwen2.5-0.5B (shown
  separately): confirmed iff A collapses and B does not collapse (EN and UK); refuted iff B collapses; inconclusive otherwise. The rotation of B is that of S3
  with the seed and `d` fixed in section 2; **no claim beyond the measured models and this rotation** ("rotation cures the collapse" in general is not
  claimed). Reported next to it: the ratio `rel_EN(B) / rel_EN(A)` and the same for C (S2 against S3).
- **M2 (the collapse is specific to Qwen among the measured models).** Rows used: the T53 llama.cpp rows with V2 passed (Qwen2.5-1.5B Q8_0 and F16, EuroLLM,
  Gemma-2-9B-IT, MamayLM, BgGPT; `K q4_0 / V f16` where the grid has it, else `q4_0/q4_0`, said in the table) plus the simulator rows of A of the models whose W1
  passed; rows of other models measured by the survey branch (read with `git show`, recomputed here from their score files with `analyze_realkv.py`'s
  statistics) are added only if their score files carry the same header and a passed V2 in their own files. "Qwen" means a model whose name starts with `qwen`
  (so Qwen3 counts if measured). Confirmed iff every Qwen row collapses and no other row does; refuted iff a non-Qwen row collapses or a Qwen row does not;
  inconclusive otherwise. Each row is labelled with its source, engine, backend, weight type and regime.
- **M3 (descriptive, no verdict, not causal).** A table and a figure of `R` against `rel_EN` for every configuration of every row of M2 plus the ablation rows;
  the rank correlation (Spearman) and its bootstrap interval over rows are reported **as description only**. Rows from one model are not independent, and the
  variation of damage across configurations is the design, not an experiment on damage; no sentence of the report may say that damage causes inequality.

## 7. Diagnostics (descriptive; none of them is a test)

Script `scripts/ggmlbridge_kstats.py` (written after the gate; an amendment lists what is run if it changes), models Qwen2.5-0.5B, Qwen2.5-1.5B and the control
EuroLLM-1.7B, `legacy32`, CPU, EN windows 0-7: for every layer and every KV head, per channel over tokens, `max|k|`, `median|k|`, `max/median` and the excess
kurtosis of K **before RoPE** (the `k_proj` output, bias included) and **after RoPE**; the share of 32-blocks of K whose `max/median` exceeds 8; the relative
reconstruction error `‖K - K̂‖² / ‖K‖²` of `q4_0` and `q8_0` per block position, K and V. Weights (`safetensors`, no forward): `|k_proj.bias|` per channel and
its overlap (rank correlation; number of shared channels among the top 8 per head) with the channels with the largest `max|k|` before RoPE; for Qwen2.5-7B
the bias statistics only, read from the downloaded shards on a Kaggle CPU kernel if done at all. If W1 fails, this is all that is run.

## 8. Execution and outputs

- Order: this plan committed and pushed → code and T0 → rule-4 check → simulator runs (Kaggle CPU kernels, one per model, 0 GPU hours; the number of busy
  sessions of the account is checked before each push) → `scripts/ggmlbridge_analyze.py` (W1, the ablation table, M1-M3 from section 6; it contains the numbers
  of sections 4 and 6 as constants) → `BRIDGE_REPORT.md`.
- Score files: `results/2026-12-19_ggmlbridge/sim/<model>.<backend>.<regime>/<scheme>_<lang>.txt` (the `tenzo.kv` format; `:` and `+` become `_` in file names).
  `table_bridge.csv`, `verdict_bridge.json`, `w1.json` are written only by the analysis script from complete files.
- The files of the engine side are the committed T53 files, not re-run.

## 9. What cannot be claimed

Anything about mechanism if W1 fails (for that model); that the simulator reproduces the CUDA kernels; that rotation cures a collapse outside the measured models and
this rotation; that damage causes inequality; any statement about tasks (only teacher-forced NLL on FLORES windows); the status of the Qwen2.5-7B rows (the
owner's decision, T53 `v2_status.json` unchanged); any per-window statement under coarse quantization.

## Amendment B-A1 (device of the EuroLLM-1.7B simulator runs; written 19.12 01:30 EET, before any `ggml:*` score of any model exists)

Section 4 says "Kaggle CPU kernel, one kernel per model". That is impossible for EuroLLM-1.7B: it is gated on the Hub (T53 PLAN section 8: "local copy; gated on the
Hub, so no Kaggle"), and no ungated mirror with a verified checksum is used here. **Change:** the `HFRunner` simulator runs of EuroLLM-1.7B (`legacy32`, CPU, the local copy
that T53 used) are made on the **laptop CPU**, which is also the device of its engine set (`eurollm-1.7b.cpu.q8_0`, laptop CPU, Q8_0, committed in T53). So within the EuroLLM
comparison, engine and simulator are on one device and one compute regime (fp32 activations), as rule 2 requires. The Qwen2.5-1.5B comparison against the F16-weight engine set is
Kaggle CPU against Kaggle CPU (the engine set is the committed T53 kernel output `kernel_meta_cpu_f16.json`); against its Q8_0 set (laptop CPU) the simulator is on a different device, so
that comparison keeps the status already given in section 4 (reported, no effect on the verdict).
Nothing else changes: the gate (tolerance, "passes iff all 8 cells"), the model-by-model gating of the ablations, and the rules M1-M3 are as committed. The EuroLLM runs are made when the
laptop memory rule allows (`legacy32` holds the weights in fp32, about 7 GB; limit `MemoryMax=8G`, start only if `MemAvailable` >= 10 GB); until then the EuroLLM W1 is "not run",
the W1 of the pair is not complete, and the report says so; the Qwen models are gated on their own rows. The revisions of the Hub models run on Kaggle are pinned in the job files
(`Qwen/Qwen2.5-1.5B` 8faed761…, `Qwen/Qwen2.5-0.5B` 060db649…, the same revisions that the laptop copies carry).

## Amendment B-A2 (survey rows of M2 made operational; EuroLLM scheme names; EuroLLM memory; written 19.12 01:49 EET, before any `ggml:*` score of any model has been downloaded or read)

**Stated openly: the first item is written after the survey's P12a table was read** (`SURVEY_REPORT.md`, branch snapshot `fffdeb59`: `qwen3-8b-base`, K `q4_0`/V `f16`, `rel_EN = +0.67 % [-0.31, +1.67]`, which is a
Qwen-named row without a collapse), and after a smoke run of `scripts/ggmlbridge_analyze.py` on T53 engine rows only (M2 "confirmed" there). The text below is the literal reading of section 6 ("added only if
their score files carry the same header and a passed V2 in their own files"); it was not chosen to produce a particular verdict, and M2 is reported both with and without the survey rows.

1. **Survey rows (M2).** Source: the branch `agent2/2026-12-19-survey`, read with `git show` at one commit whose hash is written into `verdict_bridge.json` (never checked out, never edited). A set
   `<model>.<backend>.q8_0` under `results/2026-12-19_survey/scores/flores32/` is admitted iff (i) its `f16/f16` and its `q4_0/f16` (else `q4_0/q4_0`) files hold 32 windows in EN and UK, with a header that has
   `engine=llama.cpp`, `commit=7b923e60af99239b876f33c192b736623ab573cf` (the T53 pin), `type_k`/`type_v` equal to the file name; extra keys of their header (`split_mode`) are allowed and shown; (ii) the survey's own
   file `validation/v2lite_<model>_<backend>_q8_0.json` at that commit says `passed: true`. **That V2-lite (PPL inside nominal bounds plus a determinism replicate) is weaker than the T53 V2 (a ratio to an HF
   reference in [0.99, 1.01]) and the report says so next to every such row.** Weight types other than Q8_0 are not used (the T53 rows are Q8_0). Where both a `qwen3-8b-base` row and a `qwen3-8b-base-nobos` row
   qualify, both are rows (the plan does not choose between them; the BOS artefact is reported by the survey). The survey's `hf_v2_probe` on Qwen3-8B-Base (0.994-1.007 with BOS, 0.998-1.000 without) is quoted as
   context, not as a criterion. The verdict of M2 is the one with the admitted rows; the verdict without them is printed next to it. Nothing is concluded from M2 about the cause of a collapse; if it is refuted by a
   Qwen3 row, the descriptive reading is "this collapse was measured in Qwen2.5, not in Qwen3-8B-Base", no more.
2. **EuroLLM scheme names.** Ablation B is `ggml:q4_0:f16:rot` (no `:norm`: `rot` and `norm` are not combined, section 2); the only other change to the list of section 5 is F, which for EuroLLM is
   `cmp:uint4:f16:norm` (registered now: the same INT4 asymmetric quantizer on the NORM-permuted channel order, so that its 32-blocks are those of the cache; it is the only code added since the commit of T0, the
   primitives are unchanged). C (`KV8:S2`, `KV8:S3`) are the existing schemes with their own blocks (HF channel order), unchanged by rule 4. Names of the 12 EuroLLM schemes: `ggml:f16:f16`, `ggml:q4_0:f16:norm`,
   `ggml:f16:q4_0`, `ggml:q4_0:q4_0:norm`, `ggml:q8_0:q8_0:norm`, `fp`, `ggml:q4_0:f16:rot`, `ggml:q4_0:f16:prerope:norm`, `KV8:S2`, `KV8:S3`, `ggml:q8_0:f16:norm`, `cmp:uint4:f16:norm`.
3. **EuroLLM memory (corrects B-A1).** `legacy32` keeps the Linear weights in bf16 and casts one layer at a time, so "about 7 GB" in B-A1 overstated it; the peak is measured at the first run and written into the
   report. Limit `MemoryMax=6G`, start only if `MemAvailable` >= 8 GB.
4. **One kernel per model, W1 and ablations together.** The Qwen2.5-1.5B and Qwen2.5-0.5B kernels (`ggmlbridge_sim_qwen15`, `ggmlbridge_sim_qwen05`, commit ee98063) each run all 12 schemes of section 5 in one go, as
   section 4 requires (base and every scheme on one machine). The ablation rows of a model are evaluated by `ggmlbridge_analyze.py` only if its W1 passed (the gate is in the code); nothing is looked at before.

## Amendment B-A3 (the engine's attention rotation; the `hada` scheme; W1 attempt 2; engine runs with the rotation switched off; written 19.12 ~03:45 EET, AFTER W1 attempt 1 of EuroLLM-1.7B FAILED, before any `:hada` score, any `LLAMA_ATTN_ROT_DISABLE=1` score or any attempt-2 number exists)

**This amendment is written after a known failure and after a post hoc look at data. Both are stated here, and the attempt-1 results stay in the report next to the attempt-2 results.**

1. **What was found, and how.** After W1 attempt 1 failed (commit `284e097`: 4 of 8 EuroLLM cells outside `tau`, the simulator's `q4_0`-on-K damage about 4 times the engine's) and the post hoc layout
   diagnostic (`4303e4b`: neither block layout reproduces the engine), I read the pinned code for what else happens between the K projection and the cache. **The engine rotates the keys (and, for a
   quantized V cache, the values) with a Walsh-Hadamard transform before it writes a quantized cache, by default** (`src/llama-kv-cache.cpp:302-345`, `src/llama-graph.cpp:3549-3556` and `:3598-3600`,
   `ggml/src/ggml-cpu/ops.cpp:12839-12913`; full list of references and an engine check in `diag/engine_attn_rotation.json`, commit `80e266c`). Section 1 of this plan (items 4-8) describes the path of the
   cache without it: that is an omission of my reading of the code, not a property of the engine. Consequence: **every llama.cpp row with a quantized K or V cache of T53 and of the survey was measured with this rotation.** The T53
   report's description of a quantized K in this engine ("quantization acts only as rounding of the cache values") is therefore incomplete; this bridge does not edit that report (the owner's decision, question in the report).
2. **What I had seen when I wrote this.** (a) The engine check of the finding: EuroLLM-1.7B Q8_0, EN windows 0-1, laptop CPU: the default run reproduces the committed T53 `q4_0/f16` file exactly, the run with
   `LLAMA_ATTN_ROT_DISABLE=1` does not, `f16/f16` is identical in both. (b) The existing EuroLLM simulator rows of attempt 1: `ggml:q4_0:f16:rot` (S3's randomized Hadamard, no `norm`) gives `rel` EN +0.246 %,
   UK +0.436 % against the engine's +0.258 %, +0.407 %, while `ggml:q4_0:f16:norm` (no rotation) gave +1.115 %, +1.594 %. So the corrected scheme below is motivated by data already seen for EuroLLM; its
   attempt-2 pass on EuroLLM is **not** an independent test of the idea. **No Qwen2.5-1.5B simulator score had been downloaded or read at this point**, so its attempt 2 is the first test of the idea
   on data not used to form it, and the report gives the two models separately.
3. **New simulator schemes (additive; rule 4 is re-run after the edit).** `ggml:<K>:<V>:hada` and `ggml:<K>:<V>:hada:norm` (`:norm` for K of EuroLLM, as in B-A2), K, V in {`f16`, `q8_0`, `q4_0`}, in
   `python/tenzo/kv/ggml_quant.py`. Definition, following the code of the pin operation for operation in fp32:
   - `n_rot_k(D) = 0` if `D % 64 != 0`, else 64, doubled while `D % (2 n) == 0` (`llama-kv-cache.cpp:328-335`: 64 for head_dim 64, 128 for 128 and 192, 256 for 256); `n_rot_v = 64` if `D % 64 == 0` (`:337-343`).
   - `R_n x`: for every consecutive chunk of `n` channels of a head, `y = x * (1.0f/sqrtf(n))`, then the butterfly passes `len = 1, 2, 4, ... n/2` with `(u, v) -> (u+v, u-v)` (`ops.cpp:12875-12911`); `R_n` is symmetric and `R_n R_n = I` up to rounding.
   - K: if the K type is quantized (`q8_0`, `q4_0`; `f16` is not rotated, `llama-kv-cache.cpp:311-314`): `K_hat = R_n( deq( Q( R_n(K~) ) ) )`, with `K~` the K of the cache channel order (the `norm` permutation first, if the flag is set; the engine
     rotates in the permuted basis, and `R_n` does not commute with the permutation), and the permutation undone at the end. V: the same with `n_rot_v`, no permutation, if the V type is quantized.
   - The engine rotates Q instead of un-rotating K, and un-rotates the attention output instead of V (`llama-graph.cpp:3550-3551`, `:3598-3600`); that is the same function up to fp32 rounding, and the attention code of the simulator is unchanged.
   - `hada` is not combined with `rot` or `prerope`. The 12 names of section 5 remain; the new names are added next to them.
   **T0b (before any model run).** `tools/ggml_quant_ref/ggml_hadamard_ref` calls the real `ggml_mul_mat` with the hint `GGML_HINT_SRC0_IS_HADAMARD` (the FWHT path of the CPU backend) and, for information, the same
   without the hint (dense matmul with `ggml_gen_hadamard`'s matrix). `python/tests/test_ggml_quant.py` is extended: **T0b passes** iff (i) the FWHT of the simulator equals the real FWHT bit for bit for `n` in {64, 128, 256} on the T0 input
   distributions (reshaped to rows of `n`), and (ii) the whole K path of the scheme (`hada`: FWHT, `q4_0`/`q8_0`, FWHT) equals the same chain assembled from the real ggml operations (`ggml_hadamard_ref`, `ggml_quant_ref cpu`, `ggml_hadamard_ref`) bit for bit.
   Any mismatch stops the bridge, as T0 does. The distance between the FWHT path and the dense path is reported.
4. **W1 attempt 2 (post-failure).** Attempt 1 is the gate of section 4 as committed (schemes without rotation against the engine's default rows); its outcome is reported whatever it is, for EuroLLM (failed) and for Qwen2.5-1.5B (its kernel with the
   attempt-1 schemes was started before this finding; its scores are read only after this amendment is pushed). Attempt 2 has two arms, with the cells, tolerances (`tau` 0.005 / 0.02 with the 10 % switch), statistic (`delta = ln rho_sim - ln rho_engine`), bootstrap and primary sets of section 4 unchanged:
   - **Arm H (decides).** Simulator `ggml:K:V:hada[:norm]` against the engine's **default** rows (rotation on) = the committed T53 files. **Attempt 2 passes iff arm H passes for Qwen2.5-1.5B and for EuroLLM-1.7B** (all 8 cells of each).
   - **Arm P (reported; does not decide).** Simulator `ggml:K:V[:norm]` (attempt-1 schemes, no rotation) against engine rows made with `LLAMA_ATTN_ROT_DISABLE=1` (new engine sets, item 5), laptop CPU, Q8_0 weights, for both models. For Qwen2.5-1.5B the simulator is on a Kaggle CPU
     and the engine on the laptop with Q8_0 weights (the weaker pairing section 4 already gives to the Q8_0 set; said in the row).
   - **Attempt 2 is the last.** If it fails, the report says that the simulator does not reproduce the engine; all ablation rows are diagnostic, nothing is claimed about a mechanism, and no further change of the simulator is made in this session.
   - **Gating of the ablation rows.** Rows built on `hada` schemes are evaluated for a model iff its arm H passed; rows built on unrotated schemes (A, `prerope`, `cmp`, `ggml:*` without flags) carry the outcome of arm P of that model, whatever it is, in their label; rows with the randomized rotation (B, S3) have no
     engine counterpart and are labelled "simulator only". Qwen2.5-0.5B stays "W1 not run".
5. **New engine runs (the engine itself, rotation off).** Same scorer binary, same ids files (`results/2026-11-24_agent2/H3/flores_{eurollm,qwen}_{en,uk}.ids`), same arguments and device as the committed T53 laptop sets (`eurollm-1.7b.cpu.q8_0`, `qwen2.5-1.5b.cpu.q8_0`: laptop CPU, Q8_0, 6 threads, `n_ctx = n_ubatch = 512`), only the
   environment variable `LLAMA_ATTN_ROT_DISABLE=1`, configurations `q4_0/f16`, `f16/q4_0`, `q4_0/q4_0`, `q8_0/q8_0` (the base `f16/f16` has no quantized cache, so it is the same run in both modes; checked on 2 windows), EN and UK, 32 windows.
   Written to `results/2026-12-19_ggmlbridge/engine_norot/<model>.cpu.q8_0.norot/`. The on/off pair is one engine on one device. **Reported descriptively** (rel, R, CI, and the ratio off/on). There is no verdict rule. One result is already known and is stated here: the T53 default
   rows of Qwen2.5-1.5B, which have the engine's rotation, collapse (`q4_0/f16` `rel_EN` +139 %), so "the collapse disappears with the engine's rotation" is contradicted by data seen before this amendment.
6. **Rules M1-M3.** M1 as written stays (B = S3's rotation) and is reported. **M1h** is added with the same criteria and `B' = ggml:q4_0:f16:hada` in place of B, for each Qwen model (1.5B if its arm H passed; 0.5B as simulator-only "W1 not run"). M2 as written, with these changes: the engine rows are labelled "engine default, with the engine's rotation";
   its simulator rows use `B'` (the engine-faithful scheme) in place of A for the models whose arm H passed, A being reported next to them; the survey rows are admitted as in B-A2. M3 is extended by the `hada` rows and stays descriptive.
7. **New simulator runs.** Schemes `ggml:q4_0:f16:hada[:norm]`, `ggml:f16:q4_0:hada`, `ggml:q4_0:q4_0:hada[:norm]`, `ggml:q8_0:q8_0:hada[:norm]`, `ggml:q8_0:f16:hada[:norm]` (`:norm` only for EuroLLM and only where K is not `f16`), EN/UK, windows 0-31:
   EuroLLM on the laptop CPU (base `ggml:f16:f16` from the first EuroLLM run, same device and code); Qwen2.5-1.5B and Qwen2.5-0.5B in new Kaggle CPU kernels (`ggmlbridge_simh_qwen15`, `ggmlbridge_simh_qwen05`), each with `ggml:f16:f16` re-run in the same kernel as its base (and
   compared byte for byte with the base of the first kernel, reported). OLMo-2-1B is not run (no time); said in the report. The diagnostics of section 7 are unchanged.

*Corrections to B-A3 (written 19.12 03:30 EET, before any `:hada` model score, in the commit that adds the code):* (i) the time stamp in the title of B-A3 says "~03:45"; the commit `9a38dcd` was made at **03:24 EET** by the clock of the laptop. (ii) item 3 lists `n_rot_k(192) = 128`; the code of the pin gives
**64** for `head_dim = 192` (`64` is doubled only while `192 % (2 n) == 0`, and `192 % 128 != 0`); the implementation follows the code (see `n_rot_table_k_v` in `t0_ggml_quant.json`). No model in this bridge has
`head_dim = 192`; Qwen2.5-0.5B has 64, Qwen2.5-1.5B and EuroLLM-1.7B have 128. (iii) T0b passed (0 mismatching elements of 191 365 120 compared, FWHT path against the dense matmul path of ggml: largest relative difference 3.6e-7), rule 4 was re-run after the edit: 16/16 byte-identical in both regimes.

## Amendment B-A4 (descriptive diagnostic after the engine's rotation; written 19.12 04:50 EET, after W1 attempt 2 passed in both models and the first ablation rows were read; before the diagnostic is run)

Section 7 is unchanged except for one addition to `scripts/ggmlbridge_kstats.py`, written after the ablation table of B-A3 was seen (so after it was known that the engine's rotation does not remove the collapse of Qwen2.5-1.5B and
Qwen2.5-0.5B): the same relative reconstruction errors (`q4_0`, `q8_0`; K and V) and the share of 32-blocks with `max/median > 8` are also computed **after the engine's rotation** (K: `n_rot_k`, in the cache channel order; V: `n_rot_v = 64`),
as new keys `after_engine_rotation_B_A4` (the existing keys are unchanged). Run on the same three models, `legacy32`, CPU, EN windows 0-7, on the laptop (one process at a time). Descriptive; it is not a test and no rule uses it.

*Correction to B-A4 (written 19.12 04:42 by the clock of the laptop, before the diagnostic was run):* the title says "04:50"; the commit `7235a37` was made at 04:41. The clock times in the titles of B-A3 and B-A4 were estimated by me, not read from the clock, and were wrong by 20 and 9 minutes; the order of the commits (`git log`) is authoritative.

## Amendment B-A5 (owner's decisions of 19.12 evening: the engine's rotation switched off on the T53 models, OLMo-2-1B as a third W1 model, an on/off table with intervals; written 19.12 16:24 EET by the clock of the laptop, before any score of these runs exists)

**What I had seen when I wrote this.** Everything in the report up to commit `db4905a`. In particular, for the on/off comparison: the laptop CPU sets of Qwen2.5-1.5B and EuroLLM-1.7B (rotation off against the T53 default rows), so
the label pattern of item 6 for those two models is **known**; the label patterns of OLMo-2-1B, Gemma-2-9B-IT, MamayLM, BgGPT and Qwen2.5-7B are **not**: no score with `LLAMA_ATTN_ROT_DISABLE=1` exists for any of them, no OLMo-2-1B score of any kind exists.
No outcome is predicted here; the rules below decide.

### Item 4 - the T53 pair and Qwen2.5-7B with the rotation off (Kaggle T4, CUDA)

1. **What is run.** The four models of the T53 kernel `tenzo-realkv-pair` with the same repositories, the same conversion (`convert_hf_to_gguf.py` of the pin, `--outtype q8_0`), the same build kernel `tenzo-realkv-build`, the same scorer source (`tools/llamacpp_score`, unchanged since `1f62af8`), the same ids files and the same
   configurations, but with `LLAMA_ATTN_ROT_DISABLE=1` in the environment of the scoring processes: `f16/f16, q8_0/q8_0, q4_0/q4_0, q4_0/f16, f16/q4_0, q4_0/q8_0, q8_0/q4_0, q5_1/q5_1`; FLORES-32 EN/UK for all four, flores11 EN/BG for the three Gemma-2 models (as T53). Device: Kaggle T4, `fa = 1`, `ngl = 999`, one model per GPU as in T53.
   Weights Q8_0. The kernel is `notebooks/kaggle_ggmlbridge_rotoff.py` (a copy of `kaggle_realkv_run.py`; changes: the environment variable, the output name, no V4, the log filter also keeps the rotation lines, the controls below). Job: `notebooks/kaggle_jobs/ggmlbridge_rotoff_pair.json`.
2. **Controls inside the same kernel (same session, same GPUs).** For each model, with the rotation **on** (default): `q4_0/q4_0` and `q4_0/f16`, windows 0-1 of FLORES-32 EN/UK, written to `validation/ctrl_rot_on/`.
3. **Gates (any failure: the rotation-off rows of that model are not compared with T53's rows and are labelled "different session"; one re-run of a failed model is allowed and reported).**
   - **G1** the GGUF tensor signature (`audit.tensor_signature_sha256`) and the sizes of the downloaded safetensors files equal those of the T53 kernel (`results/2026-12-19_realkv/kernel_meta_pair.json`).
   - **G2** the `f16/f16` base of the new kernel against the committed T53 base: byte-identical score files, or pooled NLL ratio in [0.999, 1.001] per language and max window `|dNLL| <= 0.01` nat (the criterion of the T53 V3 on CUDA and of the survey's V2-lite).
   - **G3** the rotation-on control against the same windows of the committed T53 files: the same criterion as G2.
   - **G4** the log shows the rotation off, in every KV cache the run created: the number of lines `attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)` equals the number of configurations of the invocation; every `n_rot_k = ` and `n_rot_v = ` line has the value 0; there is no line `rotation buffer`. In the control logs there is at least one `n_rot_k` greater than 0 and a `rotation buffer` line.
4. **Rules.** P1-P5 of `results/2026-12-19_realkv/PLAN.md` section 6, unchanged, evaluated by the unchanged script `scripts/analyze_realkv.py` with `REALKV_RUN_DIR=results/2026-12-19_ggmlbridge/rotoff` (same layout `scores/<corpus>/<model>.cuda.q8_0/`; `validation/v2_status.json` there is the T53 file for the models whose G1 and G2 passed). **Verdicts are given
   separately for "rot on" (the committed T53 rows; the script is run on them again and must reproduce `results/2026-12-19_realkv/verdict.json`) and "rot off" (the new rows), never merged.** Every row names engine, backend, weight type, regime and device.
5. **Qwen2.5-7B (owner's decision, item 1 of the instruction).** The rows of Qwen2.5-7B (CUDA, T4; and the 7B anchor of C5 on the A100 of the Colab agent, read from its branch with `git show`) are reported with the label **"V2 per A4 (post hoc); V4 passed; llama.cpp is an fp32-like reference to 0.0008"** and are **outside the headline counts** (the number of models with a verdict). Their P-rules are computed and shown; their status is not changed beyond this label.
6. **Budget and process.** The two GPU kernels of this instruction (this one, and the Qwen2.5-3B kernel of B-A6) together use at most 4 GPU hours, counted as the kernel session time (as T53 section 6), one GPU kernel at a time. Expected for this kernel: about 1.1-1.3 h (T53's `pair` took 66 min). `timeout_s` 10 800. Before every push I list the state of **every** kernel of the account (`kaggle kernels list --mine` and `kaggle kernels status` of the ones that ran today), not only mine; at the time of writing all are `COMPLETE`. Outputs go to the scratchpad and only score files, validation JSON and trimmed logs are committed.

### Item 5 - OLMo-2-1B, the third model of W1

7. **Model.** `allenai/OLMo-2-0425-1B` (base, not gated, revision `a1847dff35000b4271fa70afc5db10fd29fedbdf`), `Olmo2ForCausalLM`, 16 layers, 16 heads, 16 KV heads, `head_dim` 128 (so `n_rot_k = 128`, `n_rot_v = 64`), QK-norm, NEOX rope in the pin (`llama-model.cpp:3956`, the group of Qwen2, so **no `norm` flag**), untied embeddings. The checkpoint is stored in **fp32** (5.9 GB). BOS = 100257 (`eos_token_id`; `bos_token_id` is null; the survey used the same for OLMo-2-7B),
   `vocab_rows` 100352. Its `tokenizer.json` is byte-identical to that of `allenai/OLMo-2-1124-7B` (sha256 `73fd5254624f39a8...`), so the survey's ids can be compared with mine; ids are built from the 32 committed windows (`encode_parallel_windows`, `max_scored` 511) into `results/2026-12-19_ggmlbridge/ids/`.
8. **Engine (laptop CPU, one heavy process at a time).** GGUF Q8_0 by the pinned converter; configurations `f16/f16, q4_0/f16, f16/q4_0, q4_0/q4_0, q8_0/q8_0`, FLORES-32 EN/UK, 6 threads, `n_ctx = n_ubatch = 512`, **twice**: rotation on (default) and `LLAMA_ATTN_ROT_DISABLE=1`; plus a repeat of `f16/f16` and `q4_0/q4_0` on windows 0-7 for determinism (T53 V3). The gates G2 (base on against base off: byte-identical) and G4 apply.
   V1 as T53. **V2-lite** for OLMo-2-1B: engine `f16/f16` against the simulator's `ggml:f16:f16` of the same ids, windows 0-3 EN/UK, pooled ratio in [0.99, 1.01] (the rule T53 gives Q8_0 weights); plausibility bounds of the survey's V2-lite: EN PPL in [3, 150], UK PPL in [2, 500] (models of 1.5-2.4 B in the survey; the same bounds are used here for a 1.5 B model).
9. **Simulator.** One Kaggle CPU kernel; HFRunner regime **`fp32`** (weights as stored, fp32 activations): the regime `legacy32` of the other two models is "bf16-valued weights", which is the stored precision of Qwen2.5 and EuroLLM and would **not** be the stored precision of this checkpoint; the engine converts the stored fp32 weights straight to Q8_0.
   Schemes: `ggml:f16:f16` (base), the plain `ggml:q4_0:f16`, `ggml:f16:q4_0`, `ggml:q4_0:q4_0`, `ggml:q8_0:q8_0` and their `:hada` versions; EN/UK, windows 0-31. Job `ggmlbridge_sim_olmo2.json`.
10. **W1 for OLMo-2-1B.** The cells (4 configurations x EN/UK), the statistic (`delta = ln rho_sim - ln rho_engine`), the tolerance (`tau = 0.005` when the engine `rel_L` < 10 %, `0.02` otherwise), the bootstrap and the arms are those of section 4 and B-A3 item 4, unchanged: **arm H** (simulator `hada` against the engine's default rows) and **arm P** (simulator plain against the engine with the
    rotation off). Primary engine set: laptop CPU, Q8_0 (the same weaker pairing as EuroLLM: the simulator on a Kaggle CPU, the engine on the laptop; said in the row). **There is one attempt**, and the outcome is reported whatever it is. This is the first model whose schemes, tolerance and cells were all fixed before any of its scores existed. It does not
    change the verdict "W1 attempt 2 passed for Qwen2.5-1.5B and EuroLLM-1.7B"; it is a third row ("W1 holds / does not hold for a model with QK-norm and 16 KV heads"). If it fails, no change of the simulator is made in this session.

### Item 6 - the on/off table

11. **Cells.** For every model with both sets - Qwen2.5-1.5B, EuroLLM-1.7B, OLMo-2-1B (laptop CPU, Q8_0), Gemma-2-9B-IT, MamayLM, BgGPT, Qwen2.5-7B (T4 CUDA, Q8_0; "on" = the committed T53 rows, valid only if G3 passed), Qwen2.5-0.5B and Qwen2.5-3B (when B-A6 data exist) - and for every configuration with a quantized K or V cache present in both sets, and for EN and for
    the pair language(s) of the corpus (UK on FLORES-32; BG on flores11): `rel_L(on)`, `rel_L(off)`, `D_L = rel_L(off) - rel_L(on)`, `R(on)`, `R(off)`, `D_R = R(off) - R(on)`, in percentage points, with 95 % intervals from one paired bootstrap (windows resampled jointly for on, off, EN and the language; 10 000 resamples; `default_rng(0).integers(0, N, (10000, N))`, `N` = 32 or 48).
12. **Labels (descriptive, a function of the intervals only; no verdict).** For a language `L`: `rot lowers L` if the interval of `D_L` is above 0; `rot raises L` if it is below 0; `no difference` otherwise; `no harm` if the upper bound of `rel_L` is at most 0.5 pp in both sets. The pattern of a cell is the pair (EN label, UK/BG label). The statement the owner asked to be
    checked, "rotation lowers the harm on EN but not on UK", is called **"EN only"** in a cell iff EN is `rot lowers` and the language is `no difference` or `rot raises`; **"both lowered"** iff both are `rot lowers`; the other patterns are named as they come. The table also gives, per model, the cell count of every pattern. Nothing is said about a mechanism, and a pattern of one model is not carried to another.
13. **Sources.** Rows come from the committed score files only; the table is produced by `scripts/ggmlbridge_rotation_table.py` (new) and written to `results/2026-12-19_ggmlbridge/rotation_table.{csv,md}`; the code of the bootstrap is the code of `scripts/analyze_realkv.py` (`analyze_matched_difficulty` functions).

*Correction to B-A5 (written 19.12 16:30 EET by the clock of the laptop, before any OLMo-2-1B score exists, in the commit that adds its ids):* items 7 and 8 say that the OLMo-2-1B windows are built with `max_scored` 511 and scored at `n_ctx = n_ubatch = 512`. That was an assumption about the tokenizer that I had not checked. With the
tokenizer of OLMo-2 the 32 T53 windows have **up to 607 scored tokens in UK** (EN: 228); the ids are byte-identical to the survey's `flores32_olmo2_{en,uk}.ids` (same tokenizer, same windows; compared with `git show`). The scorer takes `n_ctx` from the longest window of the invocation (rounded up to a multiple of 256), so
OLMo-2-1B is scored with **`n_ctx = n_ubatch = 768` for EN and UK together, in both modes (rotation on and off)**; nothing is truncated. This is the only change; no comparison in this bridge crosses models with different `n_ctx` except through each model's own `f16/f16` base. `scripts/ggmlbridge_make_ids.py` makes the ids (`--max-scored 0`).

## Amendment B-A6 (E13 grid C on Qwen2.5-0.5B and Qwen2.5-3B, owner's instruction item 7; written 19.12 16:32 EET by the clock of the laptop, before any score of these two models on the new languages or with the rotation off exists)

**Source and hash of the plan.** `origin/claude/2026-12-20-e13`, commit `142bf18d18b323d0229a8af8cd1a6d3db34c7b92` ("E13: pre-registration (coordinator plan)"), file `results/2026-12-20_e13/PLAN.md`, git blob `e10935bbe6aadab7813bcae75609490e03ea7e4b`,
sha256 `087cb48fa3be5222d85c6f7c55062046a3d3e2bc1ecf38a89f1832d46a080a2a` (read with `git show`; the branch holds only this commit; nothing in it was edited). This amendment follows sections 2, 3, 5 and 6 of that plan. **The plan's amendment A1 (how the FLORES windows of other languages are cut) does not exist yet;** what I do below is the literal reading of
"the same sentences and the same way of cutting windows as FLORES-32 of T53", and the E13 session reconciles it with its own A1. The scores of this block are rows for the E13 table; **no E13 verdict (S1-S4) is evaluated here.** These two models are members of set S of that plan; they are not an E13 result of the E13 session.

1. **Models.** `Qwen/Qwen2.5-0.5B` (revision `060db6499f32faf8b98477b0a26969ef7d8b9987`; laptop CPU, GGUF Q8_0, 6 threads) and `Qwen/Qwen2.5-3B` (revision `3aab1f1954e9cc14eb9509a215f9e5ca08227a9b`; Kaggle T4, CUDA, GGUF Q8_0, `ngl 999`, one GPU, kernel `tenzo-ggmlbridge-e13-qwen3b`), both base models, `Qwen2ForCausalLM`.
   Engine llama.cpp `7b923e6`, scorer `tools/llamacpp_score` (T53), flash attention on. **`n_kv_head` from `config.json` (recorded separately, as asked):** Qwen2.5-0.5B 2 (24 layers, 14 attention heads, `hidden_size` 896, `head_dim` 64, so 24 x 2 x 64 = 3072 K elements per token and the same for V; `n_rot_k = 64`, `n_rot_v = 64`);
   Qwen2.5-3B 2 (36 layers, 16 attention heads, `hidden_size` 2048, `head_dim` 128, 36 x 2 x 128 = 9216 K elements per token; `n_rot_k = 128`, `n_rot_v = 64`). For reference, Qwen2.5-1.5B: 2 (28 x 2 x 128 = 7168). `tokenizer.json` of Qwen2.5-0.5B, 1.5B, 3B and 7B is byte-identical (sha256 `c0382117ea329cdf...`), so the committed Qwen ids serve all of them.
2. **Grid C of section 2 of the plan (11 configurations).** `f16/f16` (`rot = na`) and, each with the rotation on (default) and off (`LLAMA_ATTN_ROT_DISABLE=1`): `q8_0/q8_0`, `q8_0/q4_0`, `q4_0/f16`, `f16/q4_0`, `q4_0/q4_0`. `f16/f16` is run in every invocation (it is the base of the invocation, and it checks that the two modes share a base).
   Bytes per token `n_layer x n_kv_head x head_dim x (b_K + b_V) / 8` with 16, 8.5, 6, 4.5 bits per element; compared with the `llama_kv_cache` buffer sizes of the run logs for every pair of types and both models (reported).
3. **Languages and windows (section 3 of the plan).** EN and the main languages `deu_Latn`, `ukr_Cyrl`, `bul_Cyrl`, `pol_Latn`, `ces_Latn`, `tur_Latn`, `ell_Grek` (the codes checked against the file names of the FLORES-200 archive; its sha256 `b8b0b767...` is the one recorded in `flores_windows_meta.json`). **Windows:** the 32 windows of T53 are the sentence ranges `sent_start .. sent_end` of devtest (209 sentences); for each language
   the same sentence ranges, stripped and joined by one space (`scripts/ggmlbridge_make_ids.py`; for EN and UK the script asserts the committed text hashes, 64/64 match, and the ids equal the committed `flores_qwen_{en,uk}.ids`). Ids: BOS 151643, then the tokens of the window text; `results/2026-12-19_ggmlbridge/ids/flores32_qwen_<lang>.ids`, counts and hashes in `meta_qwen_e13.json` (no raw text in the repository).
   **Longest window (scored tokens), Qwen tokenizer:** EN 249, DE 337, UK 511, BG 479, PL 392, CS 431, TR 349, **EL 1039 - every one of the 32 Greek windows is longer than 511 tokens** (Qwen2.5 spends about one token per Greek character). The scorer takes `n_ctx` from the longest window of an invocation (rounded up to a multiple of 256).
   **Rule (fixed here, after seeing token counts only, no NLL):** the seven languages EN, DE, UK, BG, PL, CS, TR are scored in one invocation (`n_ctx = n_ubatch = 512`, as T53); Greek is scored in a **separate invocation, `n_ctx = n_ubatch = 1280`**, with its own `f16/f16` base in that invocation; windows are never truncated or re-cut. `rel_EL` is relative to the base of the Greek invocation and `R_EL = rel_EL - rel_EN` uses
   the EN of the 512 invocation: the `n_ctx` differs between the two terms, and the rows say so (`n_ctx` column). The check that `n_ctx` alone does not move the base: EN windows 0-7 of Qwen2.5-0.5B, `f16/f16`, `n_ctx` 512 against 1280, pooled ratio in [0.9999, 1.0001] (reported; if it fails, the Greek rows are labelled "n_ctx not comparable").
4. **Gates.** **V1** (T53 section 7, `scripts/realkv_v1_tokens.py`) for every (model, language); a pair that fails has no rows. **V2-lite**, per model, with the numbers reported: (a) all window NLLs finite; EN PPL in [3, 150], UK PPL in [2, 500] (survey bounds for models of 1.5-2.4 B); (b) determinism: `f16/f16` repeated on windows 0-1 EN/UK, byte-identical on CPU, pooled ratio in [0.999, 1.001] and max window `|dNLL| <= 0.01` nat on CUDA;
   (c) the logs show `flash_attn` enabled and `kvdev` on the device, graph splits constant over the configurations; (d) GGUF tensor-type audit and SHA-256 recorded; (e) the base against HF: windows 0-1 EN/UK, engine `f16/f16` against `tenzo.kv` regime `fp32` (CPU), pooled ratio in [0.99, 1.01] (the rule of T53 V2 for Q8_0 weights); for the 3B model the HF run is a Kaggle CPU kernel (12 GB of fp32 weights do not fit the laptop's rule).
   **G2/G4 of B-A5 apply:** in every invocation the rotation-off logs must show `attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)` and `n_rot_k = 0` / `n_rot_v = 0` for every KV cache created, the rotation-on logs `n_rot_k > 0` for a quantized K; a failing invocation is discarded and re-run once, reported.
5. **Statistics and the CSV (sections 5 and 6 of the plan).** Bootstrap: 10 000 resamples of the window indices, `default_rng(0).integers(0, 32, (10000, 32))`, one index set for all configurations, languages and both rotation modes (windows are parallel), 95 % percentile intervals, pooled statistics - the code of `scripts/analyze_realkv.py`. Columns of the CSV exactly as in section 6, one row per (model, weights, device, rot, K, V, language), with these conventions
   (the plan does not fix them): `rel` and `rel_lo/hi` in per cent; `R` in percentage points (`R_EN = 0`); `nll_base` and `nll` are the pooled sums of the NLL of the scored tokens of the 32 windows in nats; `n_tokens` the scored tokens; `n_chars` the Unicode characters of the window texts (`len` of the joined string); `dnll_char = (nll - nll_base) / n_chars`, with the same bootstrap;
   `rot` in {`on`, `off`, `na`}; `device` = backend and CPU/GPU name from the score-file header; `engine_commit` the 40-character pin; `v1` and `v2lite` = `pass`/`fail`/`not_run`. The base rows have `rot = na`. Output: `results/2026-12-19_ggmlbridge/e13_s/e13_rows.csv` written by `scripts/ggmlbridge_e13_csv.py`; the score files in `e13_s/<model>.<backend>.q8_0/<rot>/<main7|el>/`.
6. **Execution order and limits.** The laptop runs (Qwen2.5-0.5B) one heavy process at a time after the OLMo-2-1B runs of B-A5; the 3B kernel after the kernel of B-A5 item 4 has finished (one GPU kernel at a time; the two together at most 4 GPU hours); a Kaggle CPU kernel for the HF reference of the 3B (no GPU quota). The on/off table of B-A5 items 11-12 is extended to these two models and to **every** language of the grid
   (pattern of (EN, L) for each L).

## Amendment B-A7 (device of the Qwen2.5-0.5B grid C run: Kaggle T4 instead of the laptop CPU; written 21.12.2026 22:10 EET by the clock of the laptop, before any engine score of Qwen2.5-0.5B on grid C exists)

**What exists when this is written.** Simulator scores of Qwen2.5-0.5B exist (`sim/qwen2.5-0.5b.cpu.legacy32{,.hada}`); **no engine score (llama.cpp) of Qwen2.5-0.5B on grid C exists** — the laptop queue never produced a score file (only failed `systemd-run` logs in `e13_s/qwen2.5-0.5b.cpu.q8_0/`, which are removed and are not in the repository). The engine score of Qwen2.5-3B on Kaggle T4 completed (1846.2 s). Owner's decision of 21.12: Qwen2.5-0.5B is run on Kaggle T4 instead of the laptop CPU because the laptop session was interrupted; no score of this model exists.

1. **What changes relative to B-A6 for Qwen2.5-0.5B only.** Model, revision, GGUF Q8_0 (`convert_hf_to_gguf.py` of the pin), grid C (item 2: `f16/f16` and `q8_0/q8_0`, `q8_0/q4_0`, `q4_0/f16`, `f16/q4_0`, `q4_0/q4_0` with the rotation on and off), ids/windows of the eight languages, the `n_ctx` rule (main seven languages 512, Greek with EN 1280, separate invocations), V1, V2-lite, G2/G4 and CSV conventions of B-A6 item 5 stay unchanged, except where overwritten below. **Device:** Kaggle T4, CUDA, GGUF Q8_0, `ngl 999`, one GPU, the template `notebooks/kaggle_ggmlbridge_e13.py` (the same as Qwen2.5-3B) and a new job file `notebooks/kaggle_jobs/ggmlbridge_e13_qwen05.json` (same pattern as `ggmlbridge_e13_qwen3b.json`), slug `tenzo-ggmlbridge-e13-qwen05`. Output: `e13_s/qwen2.5-0.5b.cuda.q8_0/{on,off,det}/{main7,el}/`; V1 inside the kernel. B-A6 item 1 ("laptop CPU, 6 threads"), item 4(e) (HF reference on the laptop) and item 6 (laptop queue for Qwen2.5-0.5B) are cancelled for this model; the `qwen` part of the laptop queue is not run (the OLMo determinism repeat of B-A5 remains on the laptop).
2. **V2-lite (B-A6 item 4).** (a)-(d) unchanged; (b) on CUDA is the CUDA criterion already written in B-A6 (pooled ratio in [0.999, 1.001] and max window |dNLL| <= 0.01 nat, not byte-identical); (e) the HF fp32 reference (tenzo.kv, CPU, windows 0-1 EN/UK, pooled ratio in [0.99, 1.01]) is produced by a separate Kaggle CPU kernel `tenzo-ggmlbridge-hfref-qwen05` (job `notebooks/kaggle_jobs/ggmlbridge_hfref_qwen05.json`, same pattern as `ggmlbridge_hfref_qwen3b.json`, 0 GPU hours). V2-lite is not inherited (no previous run of the engine of this model exists).
3. **E13 plan A3.** `n_ctx` values satisfy A1 (512 >= 511 for the main seven languages; 1280 >= 1039 for Greek); the `n_ctx` check of B-A6 item 3 is computed on EN `f16/f16` windows 0-7 at `n_ctx` 512 against 1280 (pooled NLL ratio in [0.9999, 1.0001]); the same ratio over all 32 EN windows is reported next to it. `nll_base` and `nll` are pooled sums in nats (A3 item 3).
4. **Device column (correction to B-A6 item 5, provenance only, no change to rows or statistics).** The score-file header of a CUDA run carries `backend=cuda`, `kvdev=CUDA0` and the host CPU name but not the GPU model; `device` is written as `cuda: CUDA0 (Tesla T4)` — backend and device name from the score header, GPU model from `kernel_meta` of the same kernel (recorded by `nvidia-smi` at kernel start and committed with it); the host CPU is omitted from `device`. CPU rows keep the header's CPU name. The rows of Qwen2.5-3B are regenerated with the same convention before their commit.
5. **Data checks (implementation of B-A6 item 2, reported, not a gate).** Bytes per token (`n_layer x n_kv_head x head_dim x (b_K + b_V) / 8`) are compared with every `KV buffer size` line of the logs of both models and both rotation modes and both groups, in the configuration order of the invocation; for CUDA the comparison includes the row padding and 128-byte alignment of the pinned backend (`ggml-cuda.cu:1430-1445`, `MATRIX_ROW_PADDING = 512`, alignment 128) and is reported as observed, formula without padding, and formula with padding.
6. **Budget and order.** GPU hours of this continuation: Qwen2.5-3B 1846.2 s = 0.513 GPU-h (completed); Qwen2.5-0.5B and the G4 top-up of B-A5 item 4 (three configurations x three Gemma-family models, about 0.7 GPU-h) follow, together with the 0.513 h within the owner's limit of 4 additional GPU hours. One GPU kernel of this session at a time: Qwen2.5-0.5B first, the G4 top-up after it has finished; before every push the state of all kernels of the account is checked. The HF reference is a CPU kernel (0 GPU hours).
7. **Failed laptop logs.** The `systemd-run` failure logs in `e13_s/qwen2.5-0.5b.cpu.q8_0/` are temporary files of this session and are removed; they contain no scores and are not committed.

*Correction to B-A7 (written 21.12.2026 by the clock of the laptop, before any data):* the title says 22:10; commit `ae847bc` was made at **22:09 EET** (the timestamp was written by hand just before the commit).
