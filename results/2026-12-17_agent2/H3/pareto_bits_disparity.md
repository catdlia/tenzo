# H3 (T51): Bits vs Language Disparity Pareto on FLORES-32 (BitNet-b1.58-2B-4T)

## Plan

### Research Questions
Under the fixed `S3` cache structure (`4` INT8 sinks + `32` INT8 recent tokens + Hadamard-rotated ternary g32 keys on all non-window tokens), raising the precision of **V** outside the window (`S3V2+s4r32` 2-bit asym g32, `S3V3+s4r32` 3-bit asym g32, `S3V4+s4r32` 4-bit asym g32) tests:
1. Does `S3V4+s4r32` (`4.058` bits/elem `@512`, `4.039` mean on `FLORES-32` with `r_eff`) yield a strictly lower UK−EN disparity `R` than `S13+s4r32` (`4.039` bits/elem, K INT4 + V ternary), directly separating V-bits vs K-bits at identical bit budget?
2. Which policy achieves the lowest `R` within a `<= 3.5` effective bits/elem `@512` budget (mean of EN and UK)?
3. On `iso_loss` budgets (`1.00%`, `0.75%`, `0.50%` relative NLL loss), does the V-bits family close BitNet's UK tax cheaper (fewer extra bits/elem) than character-defined recent windows (`char_C`) or token windows (`token_r`)?

### Evaluation Protocol & Existing Baselines
- **Model & Runner:** `BitNet-b1.58-2B-4T` (`golden_bitnet.py` via `scripts/run_h3_flores.py --model bitnet --batch 32 --threads 4 --out-dir results/2026-12-17_agent2/H3/scores/bitnet`), `MemoryMax = 4G` (`MemAvailable >= 6 GB`), `B=1` parity `< 1e-6`.
- **Corpus:** `FLORES-32` EN/UK (`N = 32` identical windows from `results/2026-11-24_agent2/H3/flores_bitnet_{en,uk}.ids`).
- **New runs (`~38 min` estimated at `05:40 EET`, finishing well before `08:15`/`08:30`):**
  - Mandatory: `S3V2+s4r32` (`3.128` b/elem `@512`), `S3V4+s4r32` (`4.058` b/elem `@512`).
  - Time-permitting (included after `S3V4`): `S3V3+s4r32` (`3.593` b/elem `@512`).
- **Existing score files reused (`results/2026-11-24-b_agent2/H1/scores` & `results/2026-11-24_agent2/H3/scores/bitnet`):** `fp32`, `tenzo_int8`, `S3+s4r32`, `S13+s4r32`, `S3+s4c{80,120,160,240}`, `K8V:S3+s4c120`, and fertility-scaled token windows `r19/32`, `r32/54`.

### Metrics, Analysis Pipeline & Decision Rules
- **Convention:** `rel_L = Σ_w Δ_w / Σ_w B_w` (**pooled**), `R = rel_UK − rel_EN` (pp); `10,000` paired window bootstrap resamples, `seed = 0`. Bits per K/V element at `ctx = 512` follow `scripts/make_vbits_coverage.py` and `scripts/analyze_pareto_bits.py` (`(bits_EN + bits_UK)/2` using `r_eff` from `H1/char_window_coverage.csv`).
- **Pipeline:**
  1. `scripts/make_vbits_coverage.py --out results/2026-12-17_agent2/H3/vbits_coverage.csv`
  2. `scripts/analyze_pareto_bits.py --extra-coverage ... --extra-scores ... --out results/2026-12-17_agent2/H3`
  3. `scripts/plot_pareto_bits.py --dir results/2026-12-17_agent2/H3`
  4. `scripts/analyze_iso_loss_bits.py --families token_r,char_C,v_bits --extra-coverage ... --extra-scores ... --out results/2026-12-17_agent2/H3/iso_loss`
  5. Paired bootstrap `R(S13+s4r32) - R(S3V4+s4r32)` 95% CI (`seed = 0`, `N = 32`).
- **Decision criterion for Q1 (`S3V4` vs `S13`):** V-bits strictly outperforms K-bits at equal bit budget iff `R(S3V4) < R(S13)` with 95% CI of `R(S13) - R(S3V4)` strictly `> 0`.

---

## Results (`FLORES-32` BitNet-b1.58-2B-4T, `N = 32`, `2026-12-17`)

### 1. Run Verification
- **Parity (`scores/bitnet/batch_identity.json`):** `max_abs_lp_diff = 0.000e+00` (`fp32`, `S3+s4r32`) vs `B=1` golden reference.
- **V-bits PPL (`N = 32`, `run_vbits.log`, `MemoryMax = 4G`, peak RSS `2.69 GB`, `2086.5 s`):**
  - `S3V2+s4r32`: EN `24.243`, UK `249.171` (vs `S3+s4r32`: `24.108` / `248.529`, `fp32`: `24.077` / `232.019`)
  - `S3V3+s4r32`: EN `24.107`, UK `240.029`
  - `S3V4+s4r32`: EN `24.084`, UK `238.482` (vs `S13+s4r32`: `24.103` / `248.582`)

### 2. Full Pareto Table (`pareto_bits_disparity.csv`, Pooled `ΣΔ/ΣB`, `r_eff` `@512` Bits)

| Policy | Family | bits (`EN / UK`, mean) | `EN rel` | `UK rel` | `R`, pp `[95% CI]` | Pareto |
|---|---|---|---:|---:|---:|---|
| `S3 C80` | character window | `2.769` (`2.714 / 2.825`) | `+0.44%` | `+1.44%` | `+1.00 [+0.50, +1.47]` | **yes** |
| `S3 r19/32` | fertility-scaled token window | `2.810` (`2.742 / 2.877`) | `+0.33%` | `+1.26%` | `+0.93 [+0.44, +1.44]` | **yes** |
| `S3 r32` | token window (baseline) | `2.871` (`2.865 / 2.877`) | `+0.04%` | `+1.26%` | `+1.22 [+0.83, +1.64]` | |
| `S3 C120` | character window | `2.875` (`2.793 / 2.956`) | `+0.11%` | `+1.06%` | `+0.96 [+0.52, +1.39]` | |
| `S3 C160` | character window | `2.975` (`2.869 / 3.081`) | `-0.01%` | `+0.74%` | `+0.74 [+0.42, +1.07]` | **yes** |
| `S3 r32/54` | fertility-scaled token window | `2.975` (`2.865 / 3.085`) | `+0.04%` | `+0.75%` | `+0.71 [+0.35, +1.07]` | **yes** |
| `S3V2 (V 2-bit)` | more bits in V (`S3V2+s4r32`) | `3.105` (`3.098 / 3.111`) | `+0.22%` | `+1.31%` | `+1.09 [+0.66, +1.55]` | |
| **`S3 C240`** | character window | **`3.159` (`3.008 / 3.310`)** | `+0.06%` | `+0.40%` | **`+0.35 [+0.11, +0.59]`** | **yes** |
| `S3V3 (V 3-bit)` | more bits in V (`S3V3+s4r32`) | `3.572` (`3.566 / 3.577`) | `+0.04%` | `+0.62%` | `+0.58 [+0.24, +0.93]` | |
| `S13 (K INT4)` | more bits in K (`S13+s4r32`) | `4.039` (`4.034 / 4.044`) | `+0.03%` | `+1.27%` | `+1.23 [+1.00, +1.47]` | |
| `S3V4 (V 4-bit)` | more bits in V (`S3V4+s4r32`) | `4.039` (`4.034 / 4.044`) | `+0.01%` | `+0.50%` | `+0.50 [+0.14, +0.85]` | |
| `V-only C120` | character window (`K8V:S3+s4c120`) | `5.500` (`5.459 / 5.541`) | `+0.07%` | `+1.00%` | `+0.93 [+0.63, +1.25]` | |
| `INT8` | reference (`tenzo_int8`) | `8.125` (`8.125 / 8.125`) | `+0.03%` | `+0.03%` | `-0.00 [-0.08, +0.07]` | **yes** |

*(Note: using full `36`-slot constant `ctx = 512`, `S3V2/V3/V4+s4r32` cost `3.128 / 3.593 / 4.058` b/elem, with `S3V4` and `S13` identically `4.058`.)*

![T51 bits vs disparity Pareto](pareto_bits_disparity.png)

### 3. Iso-Loss Comparison (`iso_loss/iso_loss_bits.csv`, per-window `mean(Δ/B)` convention)

| Family | Target `rel` | EN bits `[95% CI]` | UK bits `[95% CI]` | `tax` (`UK − EN` bits) `[95% CI]` | UK status (`censored` share) |
|---|---:|---|---|---|---|
| `token_r` | `1.00%` | `2.644 [2.630, 2.697]` (`r=9.1`) | `2.965 [2.877, 3.085]` (`r=38.3`) | `+0.321 [+0.220, +0.431]` | `interior` (`0.00`) |
| `char_C` | `1.00%` | `2.714 [2.714, 2.714]` (`left`) | `2.985 [2.856, 3.095]` (`r=40.2`) | `+0.272 [+0.142, +0.381]` | `interior` (`0.00`) |
| `v_bits` | `1.00%` | `2.865 [2.865, 2.865]` (`left`) | `3.339 [2.877, 3.542]` | `+0.475 [+0.013, +0.678]` | `interior` (`0.00`) |
| `token_r` | `0.75%` | `2.674 [2.630, 2.726]` (`r=11.8`) | `3.092 [2.938, 3.226]` (`r=49.9`) | `+0.418 [+0.256, +0.555]` | `interior` (`0.00`) |
| `char_C` | `0.75%` | `2.714 [2.714, 2.714]` (`left`) | `3.078 [2.961, 3.219]` (`r=48.6`) | `+0.365 [+0.248, +0.505]` | `interior` (`0.00`) |
| `v_bits` | `0.75%` | `2.865 [2.865, 2.865]` (`left`) | `3.510 [3.298, 3.936]` | `+0.645 [+0.434, +1.071]` | `interior` (`0.06`) |
| `token_r` | `0.50%` | `2.715 [2.658, 2.776]` (`r=15.5`) | `3.254 [3.056, 3.399]` (`r=64.6`) | `+0.539 [+0.343, +0.696]` | `interior` (`0.02`) |
| `char_C` | `0.50%` | `2.714 [2.714, 2.761]` (`left`) | `3.249 [3.062, 3.304]` (`r=64.2`) | `+0.536 [+0.344, +0.588]` | `interior` (`0.20`) |
| `v_bits` | `0.50%` | `2.865 [2.865, 2.865]` (`left`) | `nan [3.455, 4.032]` | `nan [+0.590, +1.167]` | `censored` (`0.56`) |

### 4. Answers to T51 Questions

1. **Does `S3V4` (`K` ternary, `V` INT4) give smaller `R` than `S13` (`K` INT4, `V` ternary) at identical bit budget (`4.039` bits)?**
   - **Yes, decisively.** `S3V4+s4r32` yields **`R = +0.50 [+0.14, +0.85] pp`** (`D = +8.37 [+3.55, +13.23]`) versus `S13+s4r32` **`R = +1.23 [+1.00, +1.47] pp`** (`D = +20.95 [+17.49, +24.54]`).
   - Paired window bootstrap contrast: **`R(S13) − R(S3V4) = +0.737 [+0.450, +1.015] pp`** (`P(<=0) = 0.0000`) — a `59.8%` cut in `R` (`60.0%` in `D`) at literally zero extra bits, directly confirming `H4`'s finding that **V** carries the disparity.
2. **What gives the lowest `R` within `<= 3.5` bits/elem?**
   - **`S3 C240` (`S3+s4c240`)** at **`3.159`** bits/elem: **`R = +0.35 [+0.11, +0.59] pp`** (`D = +6.40 [+3.11, +9.63]`).
   - `S3V2+s4r32` (`3.105` bits) remains at `R = +1.09 [+0.66, +1.55] pp`, and `S3V3+s4r32` (`3.572` bits, just above `3.5`) reaches `R = +0.58 [+0.24, +0.93] pp`. None of `S3V2/V3/V4` sits on the empirical FLORES-32 Pareto frontier.
3. **Does the V-bits path close BitNet's UK tax cheaper than the character window?**
   - **No (at `FLORES-32` lengths, `<= 349` UK tokens).** `S3 C240` (`3.159` bits) achieves lower disparity than `S3V4` (`4.039` bits, `R = +0.35` vs `+0.50`, `diff = +0.149 [-0.183, +0.478] pp`) while spending `0.88` fewer bits/elem. On `iso_loss`, reaching `1.00%` / `0.75%` UK loss requires `2.99` / `3.08` bits via `char_C` (`tax +0.27 / +0.37`) vs `3.34` / `3.51` bits via `v_bits` (`tax +0.47 / +0.65`), and `56%` of bootstrap resamples fail to reach `0.50%` under `v_bits` (`mean rel` `0.525%` at `S3V4`).
   - *Context-length caveat:* Character windows add INT8 recent slots (`~64–70` tokens for `C240`), which dominate short windows (`~307` tokens) where recency carries most attention mass; at much longer contexts (`ctx = 4096–8192`) a fixed character window shrinks to `< 2%` of the sequence, whereas `S3V4` uniformly upgrades every non-window V position to INT4 (`3.75` asymptotic b/elem vs `2.5` for `S3`).

