# B1 Reference Speed Benchmarks on Raspberry Pi 4B (`rpi4`)

- **Provenance:** `results/2026-12-17_rpi4/B1/b1_summary.csv` (`scripts/b1_idle_runner.sh`, pinned CPUs `0-3` [4 × Cortex-A72], `foreign_cpu < 0.05`, `throttled` zero current/new sticky bits, `temp_max < 80.0 °C`, `freq_min >= 0.97 × max`, `swap_delta == 0`).
- **Completed valid items:** `13/15`.

## 1. Runner Gate & Telemetry (`b1_summary.csv` + `rpi_telemetry.csv`)

| Item | Status | Attempt | `load1` (`before→after`) | `foreign_cpu` | `temp_max` (°C) | `freq_min` (MHz) | `throttled` | `swap Δ` |
|---|---|---:|---|---:|---:|---:|---|---:|
| `b2_stream` | `valid` | 1 | `0.62→0.73` | `0.0210` | 43.8 | 2147.55 | `0x0→0x0` | 0 |
| `b2_decode_scaling` | `valid` | 1 | `0.57→3.98` | `0.0059` | 62.8 | 2147.50 | `0x0→0x0` | 0 |
| `e2e_fair_pp16` | `invalid_freq` | 1 | `0.85→4.13` | `0.0075` | 69.1 | 1500.40 | `0x0→0x0` | 0 |
| `e2e_fair_pp16` | `invalid_swap` | 2 | `0.36→4.11` | `0.0077` | 69.1 | 2147.50 | `0x0→0x0` | 1 |
| `e2e_fair_pp16` | `invalid_freq` | 3 | `0.45→4.01` | `0.0077` | 68.1 | 1400.36 | `0x0→0x0` | 0 |
| `e2e_fair_pp128` | `invalid_freq` | 1 | `0.46→4.20` | `0.0075` | 74.5 | 1900.44 | `0x0→0x0` | 0 |
| `e2e_fair_tenzo_pp128` | `valid` | 1 | `0.57→3.92` | `0.0071` | 68.6 | 2147.50 | `0x0→0x0` | 0 |
| `e2e_fair_bitnet_pp128` | `valid` | 1 | `0.71→4.04` | `0.0093` | 73.5 | 2147.50 | `0x0→0x0` | 0 |
| `e2e_fair_tenzo_pp512` | `valid` | 1 | `0.84→4.12` | `0.0073` | 71.5 | 2147.50 | `0x0→0x0` | 0 |
| `e2e_fair_bitnet_pp512` | `valid` | 1 | `0.77→4.11` | `0.0077` | 77.9 | 2147.50 | `0x0→0x0` | 0 |
| `decode_kv_modes` | `valid` | 1 | `0.60→4.22` | `0.0065` | 74.0 | 2147.50 | `0x0→0x0` | 0 |
| `ab_gemv_pp128` | `valid` | 1 | `0.72→3.97` | `0.0081` | 68.6 | 2147.50 | `0x0→0x0` | 0 |
| `ab_gemv_pp512` | `valid` | 1 | `0.69→4.32` | `0.0079` | 70.6 | 2147.50 | `0x0→0x0` | 0 |
| `ab_prefill_pp128` | `valid` | 1 | `0.64→3.64` | `0.0061` | 70.6 | 2147.50 | `0x0→0x0` | 0 |
| `ab_prefill_pp512` | `valid` | 1 | `0.63→4.20` | `0.0062` | 74.0 | 2147.50 | `0x0→0x0` | 0 |
| `e2e_fair_tenzo_pp16_perf` | `valid` | 1 | `0.80→3.79` | `0.0083` | 66.7 | 2147.50 | `0x0→0x0` | 0 |
| `e2e_fair_bitnet_pp16_perf` | `valid` | 1 | `0.77→3.94` | `0.0098` | 67.2 | 2147.50 | `0x0→0x0` | 0 |

## 2. Kernel A/B Benchmarks (`i2s` vs `lut`, `int8_fused`, `tg=128`, `5` ABBA reps = `10` runs/variant)

| Prompt | Variant | `n` | `pp_tps` median [IQR] | `tg_tps` median [IQR] |
|---|---|---:|---:|---:|
| `pp=128` | `i2s` | 10 | `5.03` [`0.01`] | `3.51` [`0.01`] |
| `pp=128` | `lut` | 10 | `6.17` [`0.02`] | `4.03` [`0.01`] |
| `pp=128` | **`i2s / lut` speedup** | — | **`0.82×`** | **`0.87×`** |
| `pp=512` | `i2s` | 10 | `4.87` [`0.02`] | `3.35` [`0.01`] |
| `pp=512` | `lut` | 10 | `5.92` [`0.05`] | `3.80` [`0.02`] |
| `pp=512` | **`i2s / lut` speedup** | — | **`0.82×`** | **`0.88×`** |

## 3. Prefill Schedule A/B (`batched chunk=32` vs `sequential`, `int8_fused`, `5` ABBA reps = `10` runs/variant)

| Prompt | Variant | `n` | `pp_tps` median [IQR] | `tg_tps` median [IQR] |
|---|---|---:|---:|---:|
| `pp=128` | `sequential` | 10 | `5.00` [`0.00`] | `3.50` [`0.00`] |
| `pp=128` | `batched` | 10 | `6.20` [`0.00`] | `3.50` [`0.00`] |
| `pp=128` | **`batched / sequential` speedup** | — | **`1.24×`** | `1.00×` |
| `pp=512` | `sequential` | 10 | `4.90` [`0.00`] | `3.40` [`0.00`] |
| `pp=512` | `batched` | 10 | `6.00` [`0.00`] | `3.40` [`0.00`] |
| `pp=512` | **`batched / sequential` speedup** | — | **`1.22×`** | `1.00×` |

## 4. End-to-End Fair Comparison (`tenzo` token-by-token prefill vs `bitnet.cpp` `i2_s`, CPUs `0-3` [4 × Cortex-A72], `threads=4`, `gen=128`, `n=5`)

| `prompt_len` | Engine | KV | `n` | `pp_tps` med [IQR] | `tg_tps` med [IQR] | `pg_tps` med [IQR] | RSS (MB) med |
|---:|---|---|---:|---:|---:|---:|---:|
| 16 | `tenzo` | `fp32` | 5 | `4.98` [`0.07`] | `3.55` [`0.02`] | `3.67` [`0.02`] | `1021.2` |
| 16 | `tenzo` | `int8_fused` | 5 | `5.00` [`0.02`] | `3.56` [`0.02`] | `3.68` [`0.02`] | `909.9` |
| 16 | `bitnet.cpp (i2_s)` | `KV f16` | 5 | `13.54` [`0.31`] | `3.19` [`0.00`] | `3.49` [`0.01`] | `1211.2` |
| 16 | `bitnet.cpp (i2_s)` | `KV q8_0` | 5 | `13.66` [`0.05`] | `3.22` [`0.00`] | `3.49` [`0.03`] | `1211.1` |
| 128 | `tenzo` | `fp32` | 5 | `5.01` [`0.01`] | `3.44` [`0.01`] | `4.08` [`0.01`] | `1021.2` |
| 128 | `tenzo` | `int8_fused` | 5 | `5.02` [`0.02`] | `3.51` [`0.01`] | `4.13` [`0.01`] | `909.9` |
| 128 | `bitnet.cpp (i2_s)` | `KV f16` | 5 | `14.32` [`0.00`] | `3.20` [`0.01`] | `5.15` [`0.00`] | `1216.9` |
| 128 | `bitnet.cpp (i2_s)` | `KV q8_0` | 5 | `14.48` [`0.02`] | `3.22` [`0.01`] | `5.18` [`0.00`] | `1217.1` |
| 512 | `tenzo` | `fp32` | 5 | `4.43` [`0.03`] | `2.77` [`0.00`] | `3.96` [`0.02`] | `1021.2` |
| 512 | `tenzo` | `int8_fused` | 5 | `4.87` [`0.01`] | `3.35` [`0.02`] | `4.47` [`0.01`] | `909.9` |
| 512 | `bitnet.cpp (i2_s)` | `KV f16` | 5 | `12.58` [`0.06`] | `3.18` [`0.09`] | `7.60` [`0.19`] | `1278.9` |
| 512 | `bitnet.cpp (i2_s)` | `KV q8_0` | 5 | `13.22` [`0.03`] | `3.06` [`0.00`] | `7.64` [`0.03`] | `1258.7` |

- *Note:* Tenzo on ARM uses the untuned AVX2→NEON compatibility translation (`simd_arm_compat.h`), whereas `bitnet.cpp` uses native ARM NEON kernels (`GGML_BITNET_ARM_TL1` / `ggml_vec_dot_i2_i8_s` non-dotprod path on Cortex-A72). See `B2/bandwidth.md` for bytes-per-token attribution and STREAM bandwidth verdict.

## 5. KV-Mode Throughput Comparison (`tenzo-inference --prefill batched -c 1024`, `tg=128`, `n=3` reps)

| `pp` | KV Mode | `n` | `pp_tps` med [IQR] | `tg_tps` med [IQR] |
|---:|---|---:|---:|---:|
| 128 | `int8_fused` | 3 | `6.20` [`0.00`] | `3.50` [`0.00`] |
| 128 | `tl1_fused` | 3 | `6.20` [`0.00`] | `3.50` [`0.00`] |
| 128 | `ternary_rot` | 3 | `6.20` [`0.00`] | `3.50` [`0.00`] |
| 128 | `ternary_rot_alpha` | 3 | `6.10` [`0.05`] | `3.50` [`0.00`] |
| 512 | `int8_fused` | 3 | `6.00` [`0.00`] | `3.40` [`0.05`] |
| 512 | `tl1_fused` | 3 | `6.00` [`0.00`] | `3.40` [`0.00`] |
| 512 | `ternary_rot` | 3 | `6.00` [`0.00`] | `3.40` [`0.05`] |
| 512 | `ternary_rot_alpha` | 3 | `5.80` [`0.05`] | `3.40` [`0.00`] |
