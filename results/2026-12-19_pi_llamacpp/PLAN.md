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

---

## 6. Amendment A2 (`2026-12-19`, pre-registered BEFORE A2 runs): 16K Points for Quality-Viable Configs

- **Motivation (read-only cross-reference to T53, `claude/2026-12-19-realkv@1f62af8`):** On `Qwen2.5-1.5B` (`flores32 UK`, `Q8_0` weights, CPU), T53 measured `+138.95%` EN / `+178.53%` UK relative NLL loss for `q4_0/q4_0` and `+138.07%` EN / `+178.81%` UK for `q4_0/f16` (and similarly `+139.28%` / `+179.40%` for `q4_0/f16` on `F16` weights), showing `K = q4_0` destroys quality on this model. By contrast, `q8_0/q4_0` (`+0.12%` EN / `+0.51%` UK on `Q8_0`; `+0.16%` / `+0.69%` on `F16`) and `q8_0/q8_0` (`+0.03%` EN / `+0.27%` UK on `Q8_0`; `+0.02%` / `+0.34%` on `F16`) remain quality-viable. Because A1 trimmed `d = 16384` to `f16/f16` and `q4_0/q4_0`, Amendment A2 measures `d = 16384` speed and active Peak RSS directly for the quality-viable configurations.
- **Selected ABBA pair & justification:**
  - **`A = q8_0/q4_0` (primary), `B = q8_0/q8_0` (secondary)** in symmetric 4-item ABBA order:
    1. `d16384_abba5_q8_0_q4_0` (`-r 2`)
    2. `d16384_abba6_q8_0_q8_0` (`-r 2`)
    3. `d16384_abba7_q8_0_q8_0` (`-r 2`)
    4. `d16384_abba8_q8_0_q4_0` (`-r 2`)
  - Yield: `4` timed samples per config across `2` independent ABBA sessions, matching the exact protocol of `d16384_abba1..4` (`f16/f16` ↔ `q4_0/q4_0`).
  - *Justification for pairing `q8_0/q4_0` with `q8_0/q8_0`:* (1) balances thermal/temporal drift directly across the exact V-precision choice (`V = q4_0` vs `V = q8_0` at fixed `K = q8_0`) between the two recommended quality-viable configurations; (2) fits **both** configs comfortably before `09:00` Kyiv time with retry headroom (pairing each separately against `f16/f16` would require 8 items ≈ `6.8 h`, leaving insufficient margin before `09:00`), while `f16/f16` and `q4_0/q4_0` completed `< 2 h` earlier on the identical `rpi4` host under identical gates (`<= 0.5%` ABBA drift).
- **Time estimate from existing 16K runs (`rpi_telemetry.csv`):**
  - Observed `d = 16384 -r 2` wall times: `f16/f16` `2940–2994 s` (`49.0–49.9 min`), `q4_0/q4_0` `2720–2785 s` (`45.3–46.4 min`).
  - Expected per-item time for `q8_0/q4_0` and `q8_0/q8_0`: `~46–49 min` + `~2 min` cooldown (`<= 55.0 °C`) ≈ `~50 min/item`.
  - Total 4-item ABBA ETA: `~200 min` (`~3.33 h`). Starting around `02:10` Kyiv time gives expected finish **`~05:40–05:55` Kyiv time** (`> 3 h` margin before `09:00`; even if 1–2 items trigger their single retry, total `<= 5.0 h`, finishing `~07:15 < 09:00`). Both configs fit before `09:00`.
- **Identical hardware, build, model, flags, and gates:**
  - Same `rpi4` host, same `llama-bench` build (`v1.2.0`, commit `7b923e60af99239b876f33c192b736623ab573cf`), same GGUF (`Qwen/Qwen2.5-1.5B-Instruct-GGUF`, `qwen2.5-1.5b-instruct-q8_0.gguf`, `sha256: d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8`).
  - Same benchmark flags: `-t 4 -fa 1 -p 128 -n 64 -d 16384 -r 2 -o json`, wrapped with `/usr/bin/time -v` for active execution Peak RSS (note: `-r 0 --no-warmup -v` `llama_kv_cache` allocation MiB is already verified for all 7 configs in `rss/kv_rss_d16384_alloc.csv`).
  - Same `scripts/b1_idle_runner.sh` gates: `freq_min >= 2083.08 MHz`, `throttled == 0x0` (zero current / new sticky bits), `temp <= 55.0 °C` pre-item & `< 80.0 °C` peak, `foreign_cpu < 0.05` (dedicated session cgroup), `Δpswpin == 0`, `Δpswpout == 0`.
  - **Retry limit (per A2 rule):** `--max-attempts 2` (at most **1 retry** per item; if still invalid, record and proceed to next item).
- **Non-interference & outputs:** Appends new `d16384_abba5..8` items to `~/tenzo-bench/results/pi_llamacpp/raw/`, `b1_summary.csv`, and `rpi_telemetry.csv` without modifying or removing existing `d0_*`, `d4096_*`, `d16384_abba1..4`, or `rss/` outputs. Separate lockfile `$BASE/.pi_llamacpp_a2.lock` and PID file `PID_A2`.
- **Claims constraint:** Strictly speed and memory only — **zero quality claims** are derived from A2 runs, and any item failing gates is excluded from medians and CIs.

---

## 7. Amendment A3 (`2026-12-19`, pre-registered BEFORE A3 runs): Cost of Hadamard Attention Rotation at `d = 16384`

- **Scope & motivation:** `llama.cpp` (`7b923e60af99239b876f33c192b736623ab573cf`) enables Hadamard attention rotation by default on quantized K/V caches (`src/llama-kv-cache.cpp:302-345`; PR `#21038`). Amendment A3 measures **strictly descriptively** how much wall-clock speed (`pp`, `tg`) and active Peak RSS the default rotation costs on `rpi4` by rerunning `q8_0/q4_0` and `q4_0/q4_0` at `d = 16384` with `LLAMA_ATTN_ROT_DISABLE=1` (`rot_off`) and comparing against the completed A1/A2 `rot_on` measurements. **Zero quality claims** are derived from A3.
- **Untimed `-v` probe confirmation ([rot_disable_probe.txt](rot_disable_probe.txt)):**
  - Default env (`rot_on`), both `q8_0/q4_0` and `q4_0/q4_0`: `flash_attn = enabled`, `n_rot_k = 128`, `n_rot_v = 64` (no disable notice).
  - `LLAMA_ATTN_ROT_DISABLE=1` (`rot_off`), both `q8_0/q4_0` and `q4_0/q4_0`: `llama_kv_cache: attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)`, `n_rot_k = 0`, `n_rot_v = 0`.
- **Symmetric 4-item ABBA queue (`-r 2` per item, `4` timed samples per config, `LLAMA_ATTN_ROT_DISABLE=1` exported before each run; NO `-v` flag during timed runs):**
  1. `d16384_norot_abba1_q8_0_q4_0` (`-r 2`)
  2. `d16384_norot_abba2_q4_0_q4_0` (`-r 2`)
  3. `d16384_norot_abba3_q4_0_q4_0` (`-r 2`)
  4. `d16384_norot_abba4_q8_0_q4_0` (`-r 2`)
- **Time estimate from completed A1/A2 `d = 16384` runs:** `q8_0/q4_0` `2614–2652 s` (`43.6–44.2 min`) and `q4_0/q4_0` `2720–2785 s` (`45.3–46.4 min`) with `rot_on`; expected `rot_off` total including cooldowns `~44–48 min/item × 4 ≈ 3.0–3.2 h`.
- **Identical hardware, build, model, flags, and gates:**
  - Same `rpi4` host, same `llama-bench` build (`v1.2.0`, `7b923e60af99239b876f33c192b736623ab573cf`), same GGUF (`Qwen/Qwen2.5-1.5B-Instruct-GGUF`, `qwen2.5-1.5b-instruct-q8_0.gguf`, `sha256: d7efb072e7724d25048a4fda0a3e10b04bdef5d06b1403a1c93bd9f1240a63c8`).
  - Same flags: `-t 4 -fa 1 -p 128 -n 64 -d 16384 -r 2 -o json`, wrapped with `/usr/bin/time -v` for active Peak RSS.
  - Same `scripts/b1_idle_runner.sh` gates: `freq_min >= 2083.08 MHz`, `throttled == 0x0`, `temp <= 55.0 °C` pre-item & `< 80.0 °C` peak, `foreign_cpu < 0.05` (dedicated session cgroup), `Δpswpin == 0`, `Δpswpout == 0`, `--max-attempts 2`.
- **Non-interference & outputs:** Isolated remote directory `~/tenzo-bench/results/pi_llamacpp_a3/` (separate lockfile `$BASE/.pi_llamacpp_a3.lock`, PID file `PID_A3`), synced to `results/2026-12-19_pi_llamacpp/rpi_run_a3/`. Existing A1/A2 artifacts (`kv_speed_raw.csv`, `kv_speed_summary.csv`, `kv_rss.csv`, `speed_kv.md`) are NOT modified. Analysis script `scripts/analyze_pi_llamacpp_a3_rot.py` outputs `rot_cost_raw.csv`, `rot_cost_summary.csv`, and `rot_cost.md`.
- **Claims constraint:** Strictly descriptive speed & Peak RSS comparison of `rot_on` (A1/A2) vs `rot_off` (A3) on `rpi4` — zero quality claims; invalid items excluded from medians and CIs; note `rot_on` and `rot_off` ran in separate chronological sessions (both gated identically at `2147.50 MHz`, `throttled=0x0`).
