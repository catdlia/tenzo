# `B2-q8` Equal-Bytes Control Summary (`bitnet.cpp`, `token_embd -> Q8_0`, Raspberry Pi 4B)

- **Status:** **`DONE` (`2/2` timed items `valid` on attempt `1`, `Q8_STATUS=ready`)**
- **Build & Quantization:** `llama-quantize` compiled cleanly in `tenzo-arm64-bench:latest` (`build_quantize.log`), converting `token_embd.weight` from `F16` to `Q8_0` in `5.06 s` (`ggml-model-i2_s-embq8.gguf`, `879,986,880 B`, `sha256: 84de046ff4a92d8fc286642b2e199e01e6e3ba85f0988380ad8f6d359321faad`).

## 1. Tensor Verification & Byte Attribution (`verify_q8.py`)

Verified by `scripts/verify_gguf_q8.py` ([verify_q8.json](verify_q8.json), [verify_q8.md](verify_q8.md)):
- **Identical non-embedding tensors:** **`331 / 331`** (`210` `I2_S` = `521,017,920 B` + `121` `F32` norms = `1,761,280 B`), byte-for-byte SHA-256, dtype, and shape unchanged.
- **`token_embd.weight` (`[2560, 128256]`):** `F16` `656,670,720 B` → `Q8_0` **`348,856,320 B`** (`348.86 MB`, exact `34 B / 32 weights` pre-registered formula).
- **Total model tensor bytes per token:** **`871,635,520 B` (`0.8716 GB/tok`)** vs Tenzo `int8_fused` **`851,620,864 B` (`0.8516 GB/tok`)** and original `bitnet.cpp` (`F16` emb) **`1,179,449,920 B` (`1.1794 GB/tok`)**.
- **Exact byte ratios:** `bitnet-q8 / Tenzo = 1.0235×` (`≈ 1.02`); `bitnet-f16 / bitnet-q8 = 1.3531×`.

## 2. Correctness Gate (`G6`)

Greedy 24-token completion via `llama-cli -n 24 --temp 0 --repeat-penalty 1.0` ([g6_bitnet_q8.txt](g6_bitnet_q8.txt) vs [bitnetcpp_g6_arm.txt](../gates/bitnetcpp_g6_arm.txt)):
- **Text match:** **Exact identical output** (`0` token/character diffs):
  `The capital of France is Paris. Paris is a city that is known for its rich history, culture, and architecture. It is also a major`

## 3. Validity Telemetry (`rpi4`, `4 × Cortex-A72`, `performance`)

| Item | Attempt | Status | Temp (`start → max`) | `freq_min` | `throttled` | `foreign_cpu` | Swap Δ | Wall (s) |
|---|---:|---|---|---:|---|---:|---:|---:|
| `e2e_fair_bitnetq8_pp128` | 1 | **`valid`** | `39.4 → 70.1 °C` | `2147.50 MHz` | `0x0 → 0x0` | `0.0077` | `0` | `1042.06` |
| `b2_q8_decode_scaling` | 1 | **`valid`** | `49.1 → 61.3 °C` | `2147.50 MHz` | `0x0 → 0x0` | `0.0070` | `0` | `457.20` |

## 4. Measured Speed & Equal-Bytes Attribution (Medians `[IQR]`)

### 4.1 End-to-End Comparison `@pp=128, gen=128` (`4T`, `n=5`)
| Engine / Model | KV | GB/tok | `pp_tps` `[IQR]` | `tg_tps` `[IQR]` | `pg_tps` `[IQR]` | `RSS` (MB) | `tg` vs `bitnet-f16` |
|---|---|---:|---:|---:|---:|---:|---:|
| `bitnet.cpp` (`f16` emb, B1) | `f16` | `1.1794` | `14.32 [0.00]` | `3.20 [0.01]` | `5.15 [0.00]` | `1216.9` | `1.000×` |
| `bitnet.cpp` (`f16` emb, B1) | `q8_0` | `1.1794` | `14.48 [0.02]` | `3.22 [0.01]` | `5.18 [0.00]` | `1217.1` | `1.000×` |
| **`bitnet.cpp` (`q8_0` emb, `B2-q8`)** | **`f16`** | **`0.8716`** | **`14.50 [0.00]`** | **`4.07 [0.04]`** | **`6.25 [0.02]`** | **`923.6`** | **`1.273×`** |
| **`bitnet.cpp` (`q8_0` emb, `B2-q8`)** | **`q8_0`** | **`0.8716`** | **`14.63 [0.02]`** | **`4.14 [0.01]`** | **`6.31 [0.01]`** | **`923.7`** | **`1.285×`** |
| Tenzo (`int8_fused`, compat, B1) | `int8_fused` | `0.8516` | `5.02 [0.02]` | `3.51 [0.01]` | `4.13 [0.01]` | `909.9` | — |

- At `@pp=128` with matched bytes (`0.8716` vs `0.8516 GB/tok`), native NEON `bitnet-q8` decodes **`1.16×` (`KV f16`) to `1.18×` (`KV q8_0`) faster** than Tenzo's untuned AVX2→NEON port (`tg(Tenzo) / tg(bitnet-q8) = 0.863×` / `0.849×`), while cutting `bitnet.cpp` RSS by **`~293 MB`** (`1217 → 924 MB`).

### 4.2 Decode Thread Scaling (`pp=16, gen=64`, `KV f16`, `n=3`) vs `STREAM-Lite triad 4T = 4.004 GB/s`
| Engine / Model | GB/tok | `1T tg` | `2T tg` | `4T tg` | `4T/1T` | `4T/2T` | `implied_BW` (`4T`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Tenzo (`int8_fused`, compat) | `0.8516` | `1.37` | `2.45` | `3.59` | `2.61×` | `1.47×` | `3.06 GB/s (0.76× triad)` | **`mixed`** |
| `bitnet.cpp` (`f16` emb) | `1.1794` | `1.97` | `3.34` | `3.21` | `1.63×` | `0.96×` | `3.79 GB/s (0.95× triad)` | **`memory-bound`** |
| **`bitnet.cpp` (`q8_0` emb)** | **`0.8716`** | **`2.81 [0.01]`** | **`4.40 [0.01]`** | **`4.10 [0.01]`** | **`1.46×`** | **`0.93×`** | **`3.57 GB/s (0.89× triad)`** | **`memory-bound`** |

### 4.3 Evaluation Against Pre-Registered `PLAN.md` §2b Prediction
- **Bytes prediction (`bitnet-q8` vs `bitnet-f16`):** predicted `≈ 1.35×` (`1.3531×`); observed **`1.43×` at 1T**, **`1.32×` at 2T** (`4.40 tok/s`, peaking at `3.83 GB/s = 0.96× triad`), and **`1.28×` at 4T** (`4.10 tok/s`).
- **Equal-bytes prediction (`Tenzo / bitnet-q8`):** pre-registered `≈ 1.02` *if both engines were memory-bound*. Observed: **`0.877×` (`4T`, `3.59 / 4.10`)**, `0.557×` (`2T`, `2.45 / 4.40`), `0.488×` (`1T`, `1.37 / 2.81`).
- **Interpretation:** Even after removing the `308 MB` `F16` vs `Q8_0` embedding advantage, native NEON `bitnet-q8` remains strictly **`memory-bound`** (`0.89× triad 4T`, saturating LPDDR4 already at `2T`), directly isolating the remaining **`+14%..+18%` (`4T`)** and **`+80%` (`2T`)** gap as **compute overhead of Tenzo's untuned AVX2→NEON compatibility translation**.
