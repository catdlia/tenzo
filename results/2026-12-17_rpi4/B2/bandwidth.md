# B2-ARM: Memory Bandwidth & Bytes-per-Token Attribution on Raspberry Pi 4B

## 1. STREAM-Lite Memory Bandwidth (`3 × 128 MiB` arrays, `n=10` reps)

| Kernel | Threads | Median (GB/s) | IQR (GB/s) | Min–Max (GB/s) |
|---|---:|---:|---:|---:|
| `copy` | 1 | `6.195` | `0.350` | `4.838–6.281` |
| `copy` | 4 | `4.152` | `0.042` | `4.109–4.246` |
| `triad` | 1 | `5.441` | `0.072` | `5.121–5.473` |
| `triad` | 4 | `4.004` | `0.025` | `3.973–4.030` |

## 2. Decode Thread Scaling (`pp=16, tg=64, n=3`) & Implied Bandwidth

- Bytes streamed per decoded token (computed from model files): Tenzo `int8_fused` = **`0.8516 GB/tok`**, `bitnet.cpp` (`i2_s`) = **`1.1794 GB/tok`** (`1.385×` ratio).

| Engine | KV | 1T `tg_tps` med | 2T `tg_tps` med | 4T `tg_tps` med | `4T / 1T` | `4T / 2T` | Implied BW @ 4T (GB/s) | Implied / Triad 4T | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `tenzo` | `int8_fused` | `1.37` | `2.45` | `3.59` | `2.61×` | `1.47×` | `3.06` | `0.76×` | **`mixed`** |
| `bitnet.cpp` | `f16` | `1.97` | `3.34` | `3.21` | `1.63×` | `0.96×` | `3.79` | `0.95×` | **`memory-bound`** |

## 3. Bytes-per-Token Prediction Check

- Predicted `tg(Tenzo) / tg(bitnet.cpp)` if both memory-bound: **`1.385×`** (`1.1794 / 0.8516`).
- Observed `tg(Tenzo) / tg(bitnet.cpp)` at 4T (`pp=16, tg=64`): **`1.119×`** (`3.59 / 3.21 tok/s`).
