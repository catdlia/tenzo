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
