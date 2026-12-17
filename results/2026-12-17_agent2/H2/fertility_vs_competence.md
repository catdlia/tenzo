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

---

## Execution, Parity, and Integrity (`+ fi`)
- Executed via `scripts/run_h2_flores11.py` (sequential, 1 heavy process at a time, `MemoryMax=4G` BitNet / `6G` EuroLLM, `MemorySwapMax=0`):
  - `BitNet-b1.58-2B-4T` (`fi`, `N=48`, `22,629` scored tokens): `fp32` total NLL `96,548.998` (`1099.8s`, peak RSS `2.49 GB`, `B=1` parity `0.000e+00`); `S3+s4r32` total NLL `97,875.349` (`2275.5s`, peak RSS `2.58 GB`, `B=1` parity `0.000e+00`).
  - `EuroLLM-1.7B` (`fi`, `N=48`, `16,893` scored tokens): `fp` total NLL `40,559.487` (`566.4s`, peak RSS `4.71 GB`, `B=1` parity `6.199e-06`); `S3+s4r32` total NLL `41,238.127` (`1377.8s`, peak RSS `4.74 GB`, `B=1` parity `5.722e-06`).
- All 4 new score files (`results/2026-11-26_agent2/H2/scores/{bitnet/{fp32,S3_s4r32},eurollm/{fp,S3_s4r32}}_fi.txt`) verified: `48` windows `0..47`, `tok == len(ids) - 1`, `max |-sum(lp) - nll| <= 1.90e-08`.
- Updated `SETS["flores11"]["langs"]` in `scripts/analyze_matched_difficulty.py` and `scripts/analyze_disparity_decomposition.py` to include `"fi"` (all 11 FLORES-200 languages: `en, de, pl, uk, bg, fr, cs, hu, el, es, fi`), and added `excess` row + CLI flags to `scripts/plot_h2_flores11.py`.

---

## 10 Non-English Languages (`N = 48` windows, `S3+s4r32` vs base, pooled convention)

### BitNet-b1.58-2B-4T (`EN` base: `11,391` tok, `B_EN = 34,313.990`, `b̄_EN = 3.0124`, `rel_EN = -0.339%`)
| Lang | `φ_L` | `κ_L` | `rel_L` | `R` (pp) [95% CI] | `ratio_lt4` [95% CI] | `fragility` (nats/EN tok) [95% CI] | `excess` (nats/EN tok) [95% CI] | `D_all` / win [95% CI] | `lt4` frag % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fr` | 1.5903 | 1.6366 | +1.128% | +1.467 [+0.899, +2.330] | 4.494 [2.982, 8.944] | +0.0819 [+0.0542, +0.1245] | +0.0658 [+0.0468, +0.0924] | +15.62 [+11.08, +22.07] | +99% |
| `es` | 1.5385 | 1.7855 | +1.089% | +1.428 [+0.780, +2.342] | 4.899 [3.047, 10.260] | +0.0931 [+0.0595, +0.1416] | +0.0688 [+0.0467, +0.0979] | +16.32 [+11.15, +23.16] | +103% |
| `de` | 1.5848 | 2.0051 | +1.137% | +1.476 [+0.807, +2.461] | 5.073 [3.255, 10.574] | +0.1064 [+0.0678, +0.1641] | +0.0789 [+0.0537, +0.1127] | +18.72 [+12.65, +26.53] | +98% |
| `pl` | 1.8809 | 2.6372 | +1.592% | +1.930 [+1.296, +2.893] | 7.584 [4.829, 15.829] | +0.1820 [+0.1363, +0.2532] | +0.1366 [+0.1111, +0.1706] | +32.43 [+26.24, +40.46] | +97% |
| `el` | 2.2325 | 2.7014 | +1.935% | +2.274 [+1.613, +3.207] | 8.697 [5.489, 18.347] | +0.2124 [+0.1643, +0.2806] | +0.1677 [+0.1384, +0.2005] | +39.80 [+32.75, +47.84] | +98% |
| `cs` | 1.4965 | 2.7917 | +1.196% | +1.534 [+0.892, +2.493] | 8.878 [5.519, 18.749] | +0.1752 [+0.1283, +0.2491] | +0.1108 [+0.0842, +0.1462] | +26.29 [+19.95, +34.34] | +103% |
| **`fi`** | **1.9866** | **2.8137** | **+1.374%** | **+1.712 [+1.054, +2.677]** | **7.064 [4.400, 14.970]** | **+0.1759 [+0.1252, +0.2506]** | **+0.1266 [+0.0976, +0.1623]** | **+30.05 [+23.25, +38.69]** | **+97%** |
| `uk` | 1.6358 | 2.8591 | +1.572% | +1.910 [+1.207, +2.919] | 10.759 [6.735, 23.426] | +0.2187 [+0.1631, +0.3003] | +0.1456 [+0.1125, +0.1849] | +34.55 [+26.85, +43.69] | +102% |
| `bg` | 2.0292 | 2.9843 | +1.982% | +2.321 [+1.675, +3.269] | 10.917 [6.963, 22.997] | +0.2550 [+0.2015, +0.3331] | +0.1884 [+0.1595, +0.2226] | +44.71 [+37.68, +52.70] | +98% |
| `hu` | 2.1081 | 3.1438 | +1.523% | +1.862 [+1.200, +2.828] | 8.617 [5.386, 18.152] | +0.2209 [+0.1651, +0.3050] | +0.1545 [+0.1252, +0.1906] | +36.66 [+29.54, +45.32] | +101% |

### EuroLLM-1.7B (`EN` base: `12,532` tok, `B_EN = 32,887.528`, `b̄_EN = 2.6243`, `rel_EN = +0.643%`)
| Lang | `φ_L` | `κ_L` | `rel_L` | `R` (pp) [95% CI] | `ratio_lt4` [95% CI] | `fragility` (nats/EN tok) [95% CI] | `excess` (nats/EN tok) [95% CI] | `D_all` / win [95% CI] | `lt4` frag % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fr` | 1.3341 | 1.0781 | +0.939% | +0.296 [+0.011, +0.565] | 1.311 [1.089, 1.587] | -0.0020 [-0.0118, +0.0067] | +0.0097 [+0.0019, +0.0169] | +2.53 [+0.52, +4.47] | +55% |
| `de` | 1.2170 | 1.1361 | +0.931% | +0.289 [+0.074, +0.498] | 1.305 [1.115, 1.550] | +0.0094 [+0.0024, +0.0162] | +0.0109 [+0.0049, +0.0168] | +2.85 [+1.28, +4.36] | +75% |
| `pl` | 1.2128 | 1.1449 | +0.916% | +0.273 [-0.017, +0.562] | 1.419 [1.185, 1.709] | +0.0122 [+0.0028, +0.0217] | +0.0107 [+0.0025, +0.0189] | +2.78 [+0.68, +4.91] | +93% |
| `cs` | 1.3237 | 1.1725 | +0.814% | +0.171 [-0.115, +0.447] | 1.378 [1.118, 1.680] | +0.0067 [-0.0037, +0.0163] | +0.0082 [+0.0001, +0.0160] | +2.13 [+0.07, +4.20] | +77% |
| `es` | 1.2403 | 1.1752 | +0.641% | -0.002 [-0.253, +0.245] | 1.211 [1.023, 1.448] | -0.0011 [-0.0096, +0.0074] | +0.0029 [-0.0043, +0.0100] | +0.75 [-1.11, +2.62] | +56% |
| `bg` | 1.3865 | 1.2008 | +1.640% | +0.997 [+0.719, +1.281] | 1.679 [1.451, 1.966] | +0.0292 [+0.0200, +0.0387] | +0.0348 [+0.0261, +0.0439] | +9.09 [+6.78, +11.50] | +77% |
| **`fi`** | **1.3480** | **1.2333** | **+1.673%** | **+1.030 [+0.722, +1.357]** | **1.852 [1.582, 2.174]** | **+0.0345 [+0.0240, +0.0454]** | **+0.0373 [+0.0276, +0.0476]** | **+9.73 [+7.22, +12.46]** | **+83%** |
| `uk` | 1.4244 | 1.2599 | +1.203% | +0.560 [+0.316, +0.786] | 1.708 [1.451, 2.026] | +0.0194 [+0.0109, +0.0274] | +0.0229 [+0.0153, +0.0301] | +5.98 [+4.06, +7.89] | +82% |
| `hu` | 1.4185 | 1.2774 | +1.238% | +0.595 [+0.237, +0.918] | 1.405 [1.130, 1.718] | +0.0180 [+0.0044, +0.0299] | +0.0246 [+0.0139, +0.0344] | +6.43 [+3.74, +9.04] | +59% |
| `el` | 1.7443 | 1.3158 | +1.168% | +0.525 [+0.206, +0.849] | 1.535 [1.261, 1.875] | +0.0115 [-0.0035, +0.0253] | +0.0235 [+0.0138, +0.0335] | +6.12 [+3.61, +8.75] | +66% |

---

## Standardized Regression Across All 4 Responses (`N = 10` non-EN languages)

`corr(log φ, log κ) = +0.613`, `VIF = 1.60` (BitNet); `corr(log φ, log κ) = +0.753`, `VIF = 2.31` (EuroLLM).

| Response | Model | `β_logφ` [95% CI] | `β_logκ` [95% CI] | `ρ(y, φ)` | `ρ(y, κ)` | Pre-registered Verdict |
|---|---|---:|---:|---:|---:|---|
| `R` (primary) | `bitnet` | **+0.62** [+0.25, +0.90] | +0.30 [-0.08, +0.60] | +0.76 | +0.64 | **`tokenization`** |
| `R` (primary) | `eurollm` | +0.08 [-0.25, +0.47] | **+0.42** [+0.05, +0.68] | +0.66 | +0.54 | **`competence`** |
| `ratio_lt4` (secondary) | `bitnet` | -0.16 [-0.33, +0.03] | **+0.97** [+0.84, +1.06] | +0.36 | +0.78 | **`competence`** |
| `ratio_lt4` (secondary) | `eurollm` | -0.01 [-0.41, +0.54] | **+0.54** [+0.09, +0.80] | +0.59 | +0.59 | **`competence`** |
| `fragility` (secondary) | `bitnet` | **+0.17** [+0.01, +0.35] | **+0.83** [+0.69, +0.93] | +0.73 | +0.89 | **`both`** |
| `fragility` (secondary) | `eurollm` | -0.40 [-0.69, +0.02] | **+0.82** [+0.53, +0.98] | +0.43 | +0.58 | **`competence`** |
| `excess` (exploratory) | `bitnet` | **+0.41** [+0.18, +0.62] | **+0.63** [+0.43, +0.79] | +0.81 | +0.79 | **`both`** |
| `excess` (exploratory) | `eurollm` | +0.08 [-0.23, +0.43] | **+0.54** [+0.23, +0.76] | +0.59 | +0.60 | **`competence`** |

*Note on adding Finnish (`fi`, `N = 9 -> 10`):* Finnish has moderate EuroLLM fertility (`φ = 1.348`) and competence gap (`κ = 1.233`), yet exhibits the **largest EuroLLM disparity across all 10 non-EN languages** (`R = +1.030 pp`, `ratio_lt4 = 1.852×`, `excess = +0.0373`). With `fi` included, **both** BitNet and EuroLLM now yield a clear **`competence`** verdict on the pure per-token metric `ratio_lt4` (previously `collinear` on EuroLLM at `N = 9`, now `β_logκ = +0.54 [+0.09, +0.80]`), and EuroLLM yields `competence` on `R`, `fragility`, and `excess` as well. On BitNet, `fi` (`φ = 1.987`, `κ = 2.814`, `ratio_lt4 = 7.06×`) sits cleanly between `pl` and `bg` and leaves BitNet's four verdicts unchanged (`R → tokenization`, `ratio_lt4 → competence`, `fragility → both`, `excess → both`).

---

## Нормалізація відгуків

Усі чотири відгуки вимірюють різні проекції тієї самої асиметрії, а не суперечать один одному (повний математичний вивід — у [`results/2026-12-02_coordinator/H2_excess/README.md`](../2026-12-02_coordinator/H2_excess/README.md)):

1. **Чому `R` занижує роль компетентності:** відносна міра $R_L = \Sigma \Delta_L / \Sigma B_L - \mathrm{rel}_{\mathrm{EN}}$ ділить суму зайвої втрати $\Sigma \Delta_L$ на базову NLL мови $B_L = \kappa_L \cdot B_{\mathrm{EN}}$. Якщо шкода на контент зростає приблизно пропорційно $\kappa_L$, ділення на $\kappa_L$ скорочує цей множник у $R_L$. Точна алгебраїчна тотожність (перевірена чисельно на всіх 10 мовах, зокрема `fi`, із максимальною похибкою $4.44 \times 10^{-16}$ п.п. у BitNet та $1.11 \times 10^{-16}$ п.п. у EuroLLM):
   $$R_L = \frac{\mathrm{excess}_L}{\kappa_L \cdot \bar{b}_{\mathrm{EN}}} + \mathrm{rel}_{\mathrm{EN}}\left(\frac{1}{\kappa_L} - 1\right),$$
   де $\mathrm{excess}_L = (\Sigma \Delta_L - \Sigma \Delta_{\mathrm{EN}}) / N_{\mathrm{EN}}$ — зайві нати на той самий зміст у перерахунку на один EN-токен, без ділення на $B_L$.
2. **Чому `fragility / N_EN` теж містить `φ_L`:** доданок крихкості в розкладі Кітагави сумує $\sum_b p_{\mathrm{EN}}(b)\, \varphi_L\, (d_L(b) - d_{\mathrm{EN}}(b))$ у перерахунку на EN-токен, отже явно несе множник $\varphi_L$ (тому в BitNet він дає `both` із $\beta_{\log\varphi} = +0.17$, $\beta_{\log\kappa} = +0.83$).
3. **Чиста міра шкоди на токен (`ratio_lt4`):** зіставлення при фіксованій базовій складності $b < 4$ знімає і ділення на $B_L$, і множник $\varphi_L$. Саме `ratio_lt4` дає чисту відповідь **`competence` в обох моделях** (BitNet: $\beta_{\log\kappa} = +0.97 [+0.84, +1.06]$; EuroLLM: $\beta_{\log\kappa} = +0.54 [+0.09, +0.80]$, $\beta_{\log\varphi}$ CI $\ni 0$).
4. **Пряме контрастування за близької `φ` у BitNet:** при майже однаковій fertility (`cs`: `φ=1.50, κ=2.79` проти `fr`: `φ=1.59, κ=1.64` та `es`: `φ=1.54, κ=1.79`) вища $\kappa$ майже подвоює і поточкову шкоду `ratio_lt4` (`8.88` проти `4.49` і `4.90`), і змістовну втрату `excess` (`+0.111` проти `+0.066` і `+0.069` нат/EN-токен); аналогічно `fi` (`φ=1.99, κ=2.81`, `excess=+0.127`) відстає від `bg` (`φ=2.03, κ=2.98`, `excess=+0.188`).

### Висновок (формулювання для статті)
**Fertility ($\varphi_L$) множить кількість пошкоджених токенів, а мовна компетентність ($\kappa_L$) визначає шкоду на токен.** У ненормованих на контент відгуках (`excess`, а частково й `fragility`) діють **обидва** чинники (у BitNet обидва дають `both`: $\beta_{\log\varphi}=+0.41$, $\beta_{\log\kappa}=+0.63$ для `excess`); чиста поточкова крихкість на токен (`ratio_lt4`) в обох моделях керується саме компетентністю (`competence`). Не можна писати «$R \to \text{tokenization}$» як причинно-наслідковий висновок.

