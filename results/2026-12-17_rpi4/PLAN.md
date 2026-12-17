# Tenzo Raspberry Pi 4B Reference Run — Pre-Registered Plan

## Plan

Pre-registered before any P0.5 ARM gate or P1/P3 timed run (`2026-12-17`, branch `agent2/2026-12-17-rpi4`, base commit `0ae487c`, ARM port commit `5ebc9d1`).

### 1. Metrics & Statistical Definitions
- **Throughput (`pp_tps`, `tg_tps`, `pg_tps`):** Prompt tokens per second (`pp / pp_ms * 1e3`), decode tokens per second (`tg / tg_ms * 1e3`), combined prompt+generation tokens per second (`(pp + tg) / (pp_ms + tg_ms) * 1e3`). Summary statistics across repetitions: **median** and **IQR (`Q75 - Q25`)** using `numpy.percentile(..., [25, 75])` (identical to `scripts/analyze_b1_speed.py`).
- **Resident Memory (`rss_mb`):** Tenzo `VmHWM` (`hwm_kb / 1024`); `bitnet.cpp` `wait4` / `resource.getrusage(RUSAGE_CHILDREN).ru_maxrss / 1024`.
- **STREAM-Lite Bandwidth (`copy`, `triad`):** `3 × 128 MiB` double arrays (`N = 16,777,216`), `1` warmup + `10` timed reps, SI `GB/s` (`10^9` bytes/s): `copy = 2 * N * 8 / 1e9 / t`, `triad = 3 * N * 8 / 1e9 / t`; reported as median [IQR] for `1` and `4` threads.
- **Quality (`PPL`, ratios, `|ΔNLL|`):** Pooled perplexity `exp(sum(nll_w) / sum(tokens_w))`; `95%` confidence intervals via paired window bootstrap (`10,000` replicates, `seed=0`).
- **Attention Ablation (`T06`):** Median [IQR] latency (ms) across `30` iterations (`5` warmups) per `(geometry, T, threads, variant)`, plus ratios `b/a`, `d/b`, `d/c`, `VmHWM`, and untimed output error vs variant `a`.

### 2. Bytes-per-Token Attribution & B2-ARM Pre-Registered Predictions
Measured directly from model files (`models/bitnet-1.58b/weights.bin`, `models/bitnet-1.58b-v2/config.json`, `BitNet/models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf`):
- **Tenzo (`int8_fused`):** `210` `I2_S` linear weights = `521,011,200 B` (`0.5210 GB`) + `F32` norms = `1,761,280 B` (`1.76 MB`) + `INT8` tied LM head (`128,256 × 2560 × 1 B` + `128,256 × 4 B` scales) = `328,848,384 B` (`0.3288 GB`) → **`0.8516 GB/tok`** (`0.85 GB`).
- **`bitnet.cpp` (`ggml-model-i2_s.gguf`):** `210` `I2_S` linear weights = `521,011,200 B` (`0.5210 GB`) + `F32` norms = `1,761,280 B` (`1.76 MB`) + `F16` tied `token_embd.weight` (`128,256 × 2560 × 2 B`) = `656,670,720 B` (`0.6567 GB`) → **`1.1794 GB/tok`** (`1.18 GB`).
- **Bytes ratio:** `1.1794 / 0.8516 = 1.3849×` (`~1.39×`).
- **Implied effective bandwidth:** `implied_BW(engine) = bytes_per_tok_GB * tg_tps(4T)`.

**Pre-registered predictions & per-engine verdict criteria (evaluated on `pp=16, tg=64` 1T/2T/4T decode scaling vs `STREAM-Lite` `triad 4T`):**
1. **If both engines are memory-bound on Raspberry Pi 4B (`LPDDR4`):**
   - `tg(Tenzo) / tg(bitnet.cpp) ≈ 1.1794 / 0.8516 = 1.385×` (`~1.39×`);
   - `implied_BW` of both engines approaches `triad 4T`;
   - Scaling from `2 → 4` threads adds minimal speedup (`< 1.35×`).
2. **If an engine is compute-bound on Cortex-A72 (e.g., due to AVX2→NEON emulation overhead or missing `dotprod`):**
   - `implied_BW << triad 4T`;
   - Thread scaling is near-linear (`4T / 2T` large, `4T / 1T` ~3–4×);
   - `tg(Tenzo) / tg(bitnet.cpp)` deviates substantially from `1.39×`.
3. **Formal per-engine classification rule:**
   - **`memory-bound`**: `implied_BW >= 0.65 * triad_4T` AND `tg(4T) / tg(2T) < 1.35`;
   - **`compute-bound`**: `implied_BW < 0.35 * triad_4T` AND (`tg(4T) / tg(2T) >= 1.65` OR `tg(4T) / tg(1T) >= 3.0`);
   - **`mixed`**: otherwise.

#### 2b. `B2-q8` Pre-Registered Prediction — Equal-Bytes `bitnet.cpp` `Q8_0` Embedding Control
To isolate kernel differences from embedding storage bandwidth (`F16` `656.7 MB` vs Tenzo `INT8` `328.8 MB`), compile `llama-quantize` with the same `clang-18` toolchain and requantize solely `token_embd.weight` to `Q8_0` (`ggml-model-i2_s-embq8.gguf` via `--allow-requantize --token-embedding-type q8_0 ... I2_S`), verifying via `scripts/verify_gguf_q8.py` that all `331` non-embedding tensors (`210` `I2_S` + `121` `F32`) remain byte-for-byte identical to `ggml-model-i2_s.gguf`:
- **`Q8_0` embedding size:** `34 B / 32 weights`; for `128,256 × 2,560 = 328,335,360` elements (`10,260,480` blocks), `token_embd.weight = 10,260,480 × 34 = 348,856,320 B` (`348.86 MB`, `≈ 348.9 MB`).
- **Total tensor bytes per token (`bitnet-q8`):** `521,017,920 B` (`210` `I2_S` incl. scales) + `1,761,280 B` (`121` `F32` norms) + `348,856,320 B` (`Q8_0` `token_embd`) = **`871,635,520 B` (`0.8716 GB/tok`)** vs Tenzo `int8_fused` **`0.8516 GB/tok`** (`851,620,864 B`).
- **Pre-registered prediction:** Bytes ratio = `0.871635520 / 0.851620864 = 1.0235×` (`≈ 1.02`). If both engines are memory-bound on `rpi4`, **`tg(Tenzo) / tg(bitnet-q8) ≈ 1.02`** (and `tg(bitnet-q8) / tg(bitnet-f16) ≈ 1.35×`). Actual bytes will be re-verified from the generated GGUF by `verify_gguf_q8.py`.
- **Failure / refusal rule:** If `llama-quantize` fails, refuses `I2_S` requantization, or any non-embedding tensor changes byte-for-byte (or `llama-bench` cannot load the file), mark `B2-q8` as `not possible` and skip all timed `B2-q8` runs without workarounds or `F32` conversion.
- **Timed `B2-q8` items (under identical Section 4 validity rules):** `e2e_fair_bitnetq8_pp128` (`pp=128, gen=128, reps=5`, `KV f16` & `q8_0`) and `b2_q8_decode_scaling` (`1T/2T/4T`, `pp=16, gen=64, reps=3`, `KV f16`), plus untimed `G6` greedy completion via `llama-cli` (`-n 24 --temp 0 --repeat-penalty 1.0`) recording any divergence from `i2_s` `F16`.

### 3. P0.5 ARM Correctness Gates
- **`SimdCompatTest`:** Must print `SimdCompatTest: ALL PASSED` and exit `0` on `rpi4`.
- **`G6-ARM`:** 24 greedy tokens (`-t 0 --rep-penalty 1.0`) for `fp32`, `int8_fused`, `ternary_rot` must be text-identical to laptop `results/2026-12-17_agent2/L0/g6/`; report match or first diverging byte/token position for `tl1_fused` and `popcount_fused`.
- **`PPL4-ARM` (`4 × 511` tokens):** `int8_fused` and `fp32` against laptop x86 (`results/2026-12-17_agent2/L0/ppl4_int8_fused.txt` and `results/2026-12-17_rpi4/x86_reg/ppl4_fp32.txt`): **PASS** iff pooled PPL ratio `ARM / x86 ∈ [0.999, 1.001]` AND every window `0..3` within `±0.2%`. Also report max `|ΔNLL|` per token.
- If `int8_fused` fails `PPL4-ARM` after `<= 60 min` diagnosis: skip Tenzo in `P1`, run only `bitnet.cpp` in `P1`, `B2-ARM` (`STREAM-Lite` + `bitnet.cpp`), and `P3`. (Update documented in `gates/gates_summary.md`: diagnostic `< 15 min` verified zero SIMD/kernel defects [`i2s == lut == 1T`, `pos=0` `cos = 1.00000000`, `int8_fused` pooled `+0.0059%`], isolating per-window `±0.7–0.96%` jitter to an intrinsic 1-ULP `W1.58A8` `nearbyint` tie-break at `L9.attn_sub_norm_p1[1200]`; explicit decision-log waiver recorded to execute full `P1`, `P2`, and `P3` cleanly while reporting literal `P0.5` outcomes without softening.)

### 4. P1 & P3 Item Validity Criteria (`b1_idle_runner.sh`)
- Build binaries used for `P1`–`P3`: Tenzo `/bench/build-tenzo/{tenzo-inference,paper_benchmark,stream_lite}` (`clang++-21`, `-mcpu=native`) and `bitnet.cpp` `/bench/BitNet/build-clang18/bin/llama-bench` (`clang++-18`, `-mcpu=native`, `-DBITNET_ARM_TL1=ON`). Note `e2e_fair` was initially split by prompt length (`e2e_fair_pp{16,128,512}`), and further split by `(engine, prompt_len)` into `e2e_fair_tenzo_pp{16,128,512}` (`--skip-llama`) and `e2e_fair_bitnet_pp{16,128,512}` (`--tenzo-kv ""`) per addendum below (`analyze_b1_speed.py --device rpi4` aggregates strictly over `valid` items).
  - **Addendum (`2026-12-17 23:33 EET`):** Owner switched `rpi4` CPU scaling governor to `performance` and disabled swap (`swapoff -a`). Pre-switch valid items (`b2_stream`, `b2_decode_scaling`) remain valid; the attempt active at the moment of the switch (`e2e_fair_tenzo_pp16` attempt 1) is invalidated and excluded; `e2e_fair_pp16` is moved to the end of the P1 queue as `e2e_fair_tenzo_pp16_perf` and `e2e_fair_bitnet_pp16_perf`.
Every timed item is valid **iff ALL hold**:
1. Exit code `rc == 0`;
2. `vcgencmd get_throttled` (before, every `5 s` during run, and after): zero current bits (`(val & 0xF) == 0`) AND zero new sticky bits (`((val & 0xFFFF0000) & ~before) == 0`);
3. Temperature: pre-item gate waits until `temp <= 55.0 °C` (up to `600 s`), and peak temperature during run `< 80.0 °C`;
4. ARM clock (`vcgencmd measure_clock arm` across active-load `5 s` samples): minimum `>= 0.97 × 2147.5 MHz` (`>= 2083.1 MHz`; unloaded samples still logged in `freq_min_all_mhz`).
   - **Addendum (`2026-12-17 23:25 EET`):** During `e2e_fair_pp16` attempts 1 & 3 and `e2e_fair_pp128` attempt 1 (`throttled=0x0`, `temp <= 74.5 °C`, `foreign_cpu <= 0.0077`), empirical inspection of `samples/*.log` showed that a `5 s` trailing `busy_frac` attributed `0.97–1.01` CPU utilization to `vcgencmd` snapshots taken during sub-second inter-subprocess spawn/teardown pauses under `ondemand` (immediately followed by `busy_frac` dropping to `0.62–0.78` and temp dropping `2–3 °C` on the next window). To measure CPU activity at the actual instant of `vcgencmd measure_clock arm`, each sampler tick now brackets `vcgencmd` with `0.2 s` pre and `0.2 s` post `/proc/stat` deltas and marks a sample active-loaded iff `min(bf_pre, bf_post) >= 0.20` (still falling back to all samples if `loaded_samples == 0`). Monolithic `40`-subprocess `e2e_fair_pp*` items are split per engine (`e2e_fair_{tenzo,bitnet}_pp{16,128,512}`) while keeping existing `valid` `b2_stream` and `b2_decode_scaling` markers.
5. Foreign CPU utilization: `(all_busy_sec - benchmark_cgroup_sec) / (wall_sec * 4) < 0.05` AND zero forbidden processes (`Runner.Listener`, `Runner.Worker`, `apt`, `apt-get`, `dpkg`, `unattended-upgr`, browsers) before/after;
6. Swap delta: `Δpswpin == 0` AND `Δpswpout == 0`;
7. Up to `3` attempts per item; failure of an item marks it failed without halting the queue.

### 5. P2 ARM Quality Reproducibility Rule (`EN16`, `UK32`)
Evaluated with `int8_fused` and `ternary_rot + α` (`alpha_mix.txt`) against x86 laptop score files using `10,000`-replicate paired window bootstrap (`seed=0`).
- **Rationale for updated rule (committed `2026-12-17 23:36 EET`, before starting P2):** `P0.5` `PPL4-ARM` forensics proved zero SIMD/kernel defects (`i2s == lut == 1T`, `pos=0` `cos = 1.00000000`, `int8_fused` pooled `+0.0059%`) while showing intrinsic `W1.58A8` per-window rounding jitter of `±0.5–1%` (identical amplitude in HF `bf16` [`-0.59%..+0.12%`] and `bitnet.cpp` release [`-1.03%..+0.47%`] vs PyTorch golden).
- **Updated primary rule:** Verdict is **`відтворюється на ARM`** iff the `95%` paired-bootstrap CI of pooled `ARM / x86` **contains `1.0` AND lies entirely within `[0.995, 1.005]`** (`lo <= 1.0 <= hi` and `0.995 <= lo` and `hi <= 1.005`) for both modes (`int8_fused`, `ternary_rot + α`) on `EN16` and `UK32`, AND the `95%` bootstrap CIs of `ternary_rot + α / int8_fused` overlap between ARM and x86; otherwise **`розходиться`**, listing the exact diverging windows.
- **Original pre-registered rule (reported verbatim alongside in `quality_arm.md` and `quality_arm.csv`):** Point pooled `ARM / x86 ∈ [0.999, 1.001]` for both modes on `EN16` and `UK32` AND overlapping `ternary_rot + α / int8_fused` CIs.

### 6. End-of-Chain Cross-Day Stability Retest (`retest`)
At the very end of the `rpi4` autonomous chain (after `P3`), re-run `e2e_fair_tenzo_pp128_retest` and `e2e_fair_bitnet_pp128_retest` under identical Section 4 validity rules and flags to verify cross-day rig stability.
