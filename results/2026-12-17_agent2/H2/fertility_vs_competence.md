# H2 (T50 Part 2, Completion): Fertility vs Competence Across All 11 FLORES-200 Languages (`+ fi`)

## Plan

### Context & Continuation Scope
This run completes `H2` pre-registered at commit `8f16cde` (`results/2026-11-26_agent2/H2/fertility_vs_competence.md`), where `10` of `11` languages (`en` + `de, pl, uk, bg, fr, cs, hu, el, es`) were scored on both `BitNet-b1.58-2B-4T` and `EuroLLM-1.7B`, and the 11th language (`fi`, `fin_Latn`, agglutinative Uralic) was deferred past the `2026-11-26` `08:30` `D5` cutoff.

### Execution Protocol (`N = 48` fixed-boundary windows)
- **Inputs:** Existing fixed-boundary `.ids` files (`results/2026-11-26_agent2/H2/flores11_{bitnet,eurollm}_fi.ids`, `48` windows, `0` dropped, `0` 32-gram overlap).
- **Runs (sequential, one heavy process at a time, via `scripts/run_h2_flores11.py`):**
  1. `BitNet-b1.58-2B-4T`: `--model bitnet --langs fi --batch 24 --threads 4` under `MemoryMax=4G` (`MemAvailable >= 6 GB`), `B=1` parity `< 1e-6`.
  2. `EuroLLM-1.7B`: `--model eurollm --langs fi --batch 24 --threads 6` under `MemoryMax=6G` (`MemAvailable >= 8 GB`), `B=1` parity `< 1e-5`.
- **Schemes:** baseline (`fp32` BitNet, `fp` EuroLLM) and `S3+s4r32`.
- **Outputs:** Score files written to `results/2026-11-26_agent2/H2/scores/{bitnet,eurollm}/{fp32,fp,S3_s4r32}_fi.txt` (existing 10 languages untouched; verified 48 windows, `tok = len(ids) - 1`, `sum(lp) == -NLL`).

### Analyses & Decision Rules (`N_non_en = 10`, `N_windows = 48`, `boot = 10,000`, `seed = 0`)
- Add `"fi"` to `SETS["flores11"]` in `scripts/analyze_matched_difficulty.py` and `scripts/analyze_disparity_decomposition.py`.
- Recompute:
  1. `scripts/analyze_matched_difficulty.py --out results/2026-12-17_agent2/H2/matched_difficulty`
  2. `scripts/analyze_disparity_decomposition.py --out results/2026-12-17_agent2/H2/decomposition`
  3. `scripts/analyze_fertility_vs_competence.py --set flores11 --response {R,ratio_lt4,fragility,excess} --out results/2026-12-17_agent2/H2/regression`
- **Pre-registered decision rule (`8f16cde`):** Applied per model across `R` (primary), `ratio_lt4`, `fragility`, and exploratory `excess = (ΣΔ_L − ΣΔ_EN)/N_EN` (`results/2026-12-02_coordinator/H2_excess/README.md`):
  - `tokenization`: `95% CI(β_logφ) > 0` and `0 ∈ 95% CI(β_logκ)` (`VIF <= 5`);
  - `competence`: `95% CI(β_logκ) > 0` and `0 ∈ 95% CI(β_logφ)` (`VIF <= 5`);
  - `both`: both CIs `> 0` (`VIF <= 5`);
  - `collinear`: `VIF > 5` or both CIs include `0`.
- **Interpretation note (Coordinator Correction 1):** Report `excess` alongside the three pre-registered responses and cite the identity `R_L = excess_L / (κ_L · b̄_EN) + rel_EN · (1/κ_L − 1)`. Fertility multiplies the number of damaged tokens, while competence sets per-token damage (`ratio_lt4`).
