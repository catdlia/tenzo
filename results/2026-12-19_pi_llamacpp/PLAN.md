# A1 Pre-Registered Plan: `llama.cpp` KV-Cache Types on Raspberry Pi 4B (`rpi4`)

- **Pre-registered:** `2026-12-18` (prior to launching any timed A1 runs)
- **Scope:** Strictly **exploratory and descriptive speed & memory characterization** on `rpi4`. Zero quality/perplexity claims are derived from A1.

---

## 1. Software, Hardware, and Model Specification

- **Host:** `rpi4` (`Raspberry Pi 4 Model B Rev 1.5`, 4 × Cortex-A72 ARMv8.0-A, `7818 MiB` RAM, `2047 MiB` zram swap, `ondemand` scaling governor boosting to `2147.50 MHz` under load, Debian 13 `aarch64`, kernel `6.18.65+rpt-rpi-v8`).
- **`llama.cpp`:** Official release tag `v1.2.0`, commit `7b923e60af99239b876f33c192b736623ab573cf` (matches local `~/tenzo-refs/llama.cpp` HEAD). Built natively on `rpi4` (`GCC 14.2.0`, `CMake 3.31.6`, `Ninja 1.12.1`, `CMAKE_BUILD_TYPE=Release`, `-DGGML_NATIVE=ON` → detected `-mcpu=cortex-a72+crc+nodotprod+noi8mm+nosve+nosme`, `HAVE_FMA=1`, `HAVE_DOTPROD=0`).
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct-GGUF`, file `qwen2.5-1.5b-instruct-q8_0.gguf` (`1,894,532,128 B`, non-gated, verified `sha256: d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8`).
  - Architecture: `28` layers, `12` query heads, `2` KV heads (GQA), `head_dim = 128`, `hidden_size = 1536`, `max_position_embeddings = 32768`.

---

## 2. `-fa 0` Probe Result (Quantized V Requirement)

Untimed probe (`-t 4 -p 16 -n 8 -r 1 -o json`, raw log in [fa0_probe.txt](fa0_probe.txt)):
- `-fa 0 -ctk f16 -ctv f16`: `exit_code=0`
- `-fa 0 -ctk q4_0 -ctv f16` (quantized K only): `exit_code=0`
- `-fa 0 -ctk f16 -ctv q4_0` (quantized V only): `exit_code=1` (`llama_init_from_model: quantized V cache requires flash_attn to be enabled`)
- `-fa 0 -ctk q8_0 -ctv q8_0`: `exit_code=1` (`llama_init_from_model: quantized V cache requires flash_attn to be enabled`)
- `-fa 0 -ctk q4_0 -ctv q4_0`: `exit_code=1` (`llama_init_from_model: quantized V cache requires flash_attn to be enabled`)

Therefore, **all timed comparisons use `-fa 1`** (`--flash-attn on`) so all 7 configurations run on the identical attention backend.

---

## 3. Theoretical KV Bytes per Token

Per token across `28` layers × `2` KV heads × `128` head_dim = `7,168` elements for K and `7,168` elements for V (`14,336` total elements/token), using `f16 = 16`, `q8_0 = 8.5` (`34 B / 32`), `q4_0 = 4.5` (`18 B / 32`) bits/element:

| Config (`K / V`) | K bits/el | V bits/el | K B/tok | V B/tok | Total KV B/tok | Ratio vs `f16/f16` | KV @ `d=4096` (MiB) | KV @ `d=16384` (MiB) | `llama_kv_cache` @ `16640` cells (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `f16/f16` | 16.0 | 16.0 | 14,336 | 14,336 | **28,672** | `1.000×` | 112.00 | 448.00 | 455.00 *(verified `-v`)* |
| `q4_0/f16` | 4.5 | 16.0 | 4,032 | 14,336 | **18,368** | `0.641×` | 71.75 | 287.00 | 291.48 |
| `f16/q4_0` | 16.0 | 4.5 | 14,336 | 4,032 | **18,368** | `0.641×` | 71.75 | 287.00 | 291.48 |
| `q8_0/q8_0` | 8.5 | 8.5 | 7,616 | 7,616 | **15,232** | `0.531×` | 59.50 | 238.00 | 241.72 |
| `q4_0/q8_0` | 4.5 | 8.5 | 4,032 | 7,616 | **11,648** | `0.406×` | 45.50 | 182.00 | 184.84 |
| `q8_0/q4_0` | 8.5 | 4.5 | 7,616 | 4,032 | **11,648** | `0.406×` | 45.50 | 182.00 | 184.84 |
| `q4_0/q4_0` | 4.5 | 4.5 | 4,032 | 4,032 | **8,064** | `0.281×` | 31.50 | 126.00 | 127.97 *(verified `-v`)* |

*(Note: `llama-bench` allocates `n_ctx = n_depth + n_prompt + n_gen = 16384 + 128 + 64 = 16,640` cells after internal padding/alignment? Actually `16384 + 128 + 64 = 16,576`, rounded/aligned by `llama.cpp` to `16,640` cells = `65 × 256` cells!)*

---

## 4. Pilot Measurements, ETA, and Pre-Registered Grid Decision

Measured `f16/f16` pilot (`-t 4 -fa 1 -p 128 -n 64 -r 1`, `/usr/bin/time -v`):
- **`d = 0`:** `wall = 52.21 s`, `pp = 12.05 tok/s`, `tg = 2.47 tok/s`, `Max RSS = 3,520,272 KiB`, `temp = 54.0 °C`, `clk = 2147.50 MHz`, `throttled = 0x0`.
- **`d = 4096`:** `wall = 497.41 s` (`8.29 min`), `pp = 8.01 tok/s`, `tg = 1.29 tok/s`, `Max RSS = 3,581,248 KiB`, `temp = 57.9 °C`, `clk = 2147.55 MHz`, `throttled = 0x0`.
- **`d = 16384`:** `wall = 2,811.45 s` (`46.86 min`), `pp = 4.00 tok/s`, `tg = 0.520 tok/s`, `Max RSS = 4,282,776 KiB`, `temp = 59.9 °C` (peak observed `68.6 °C`), `clk = 2147.50 MHz`, `throttled = 0x0`.

**Full-grid ETA (`7 configs × 3 depths × 3 reps`):**
- `d = 0`: `21 × 52.21 s + 3 × 45 s ≈ 1,231 s` (`0.34 h`)
- `d = 4096`: `21 × (497.41 s + 50 s) ≈ 11,496 s` (`3.19 h`)
- `d = 16384`: `21 × (2,811.45 s + 60 s) ≈ 60,300 s` (`16.75 h`)
- **Total full ETA ≈ `20.28 hours` (`> 8 hours` limit).**

**Applied pre-registered trim rule (`<= 8 h` target, `seed = 20261219`):**
1. **`d = 0` (full `7 configs × 3 reps`):** `3` gated items (`d0_rep1`, `d0_rep2`, `d0_rep3`); each runs all 7 configs (`-r 1` each) in a fresh seeded random permutation (`~0.34 h`).
2. **`d = 4096` (full `7 configs × 3 reps`):** `21` gated items (`d4096_rep{1,2,3}_{cfg}`), ordered in 3 stratified seeded random permutations (`~3.19 h`).
3. **`d = 16384` (trimmed to the 2 extreme configs `f16/f16` and `q4_0/q4_0`):** `4` gated items in **symmetric ABBA order** (`f16/f16 → q4_0/q4_0 → q4_0/q4_0 → f16/f16`), each running `-r 2` using `llama-bench`'s verified `ctx_state` cache (depth prefill runs once per item; yields `4` timed samples per config across `2` independent ABBA sessions, `~49.5 min` per item, `~3.36 h` total).
4. **Estimated total runtime:** `0.34 + 3.19 + 3.36 ≈ 6.89 hours` (`< 8 hours`).

**Exact seeded run order (`scripts/gen_pi_llamacpp_queue.py`, `seed = 20261219`):**
- `d0_rep1`: `q8_0/q8_0, f16/f16, q4_0/f16, q4_0/q8_0, q8_0/q4_0, q4_0/q4_0, f16/q4_0`
- `d0_rep2`: `f16/f16, q4_0/q4_0, q4_0/f16, q8_0/q4_0, q8_0/q8_0, f16/q4_0, q4_0/q8_0`
- `d0_rep3`: `q4_0/q4_0, f16/q4_0, q8_0/q4_0, f16/f16, q4_0/q8_0, q4_0/f16, q8_0/q8_0`
- `d4096_rep1`: `f16/f16, f16/q4_0, q4_0/q8_0, q8_0/q8_0, q4_0/q4_0, q4_0/f16, q8_0/q4_0`
- `d4096_rep2`: `q8_0/q4_0, q4_0/q8_0, q4_0/f16, q8_0/q8_0, f16/f16, f16/q4_0, q4_0/q4_0`
- `d4096_rep3`: `q8_0/q8_0, f16/q4_0, q4_0/q4_0, f16/f16, q4_0/f16, q4_0/q8_0, q8_0/q4_0`
- `d16384_abba`: `f16/f16 (-r 2), q4_0/q4_0 (-r 2), q4_0/q4_0 (-r 2), f16/f16 (-r 2)`
- `rss_order` (`d=16384`): `q4_0/q4_0, q8_0/q8_0, f16/q4_0, q4_0/q8_0, q4_0/f16, f16/f16, q8_0/q4_0`

---

## 5. Validity Gates (`scripts/b1_idle_runner.sh`) & Memory Protocol

Every timed item is valid **iff ALL hold**:
1. Exit code `rc == 0`;
2. `vcgencmd get_throttled` (before, every `5 s`, after): `cur_any == 0` and `new_sticky_bits == 0`;
3. Temperature: pre-item gate waits until `temp <= 55.0 °C` (up to `600 s`), peak `< 80.0 °C`;
4. ARM clock on active-loaded samples (`min(bf_pre, bf_post) >= 0.20`): `freq_min >= 0.97 × 2147.5 = 2083.08 MHz`;
5. Foreign CPU utilization via dedicated session cgroup `cpu.stat`: `foreign_cpu < 0.05` and zero forbidden processes;
6. Swap delta: `Δpswpin == 0` and `Δpswpout == 0`;
7. Up to `3` attempts (`<= 2` retries). Items still failing are marked `invalid` and excluded from medians/IQRs.

**Peak RSS (`/usr/bin/time -v`) Protocol:**
- Every timed `d=0`, `d=4096`, and `d=16384` run is wrapped with `/usr/bin/time -v` (yielding **100%-faulted execution Peak RSS for all 7 configs at `d=4096`** and for `f16/f16` & `q4_0/q4_0` at `d=16384`).
- In addition, a dedicated separate pass (`run_rss_pass.sh`) runs `/usr/bin/time -v` across **all 7 configs at `d=16384`** (`-p 128 -n 64 -d 16384 -r 0 --no-warmup -v`), capturing both `Maximum resident set size (kbytes)` and `llama_kv_cache` allocated MiB (`K`, `V`, total). Both metrics are reported distinctly in `speed_kv.md`.
