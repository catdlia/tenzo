# Results — draft 0 (coordinator, 2026-11-25)

_Prose draft of the Results section for the KV-disparity paper. Numbers come from the run reports and the coordinator's re-analyses. **Audit status (2026-12-17):** `[check]` flags earlier pooled-vs-mean notes resolved into `results/paper/tables.{md,tex}` (`2026-11-24-H3` and `2026-11-24-b-H1` used per-window means; `2026-11-24-b-H3`, `2026-11-24-b-H3b`, `2026-11-24-b-H4`, `2026-11-26-H2`, `2026-12-17-H2-fi`, `2026-12-17-H3`, `2026-12-17-H4` use pooled `ΣΔ/ΣB`). `[TODO]` = deferred experiment; `[claim …]` = source._

## 4.1 The gap exists on content-matched text

**INT8 KV is essentially lossless in every model and language we test**, with one exception: Qwen2.5-1.5B, which shows a small INT8 penalty [claims 2026-11-24-H3, 2026-11-24-b-H4].

**With a ternary cache (S3+s4r32, 2.9 bits per element at 512 tokens), Ukrainian loses more than English on identical content in all three models.**
- FLORES-200, 32 windows: `[check]` draft quotes window-mean R = +1.26 pp [+0.85, +1.68] for BitNet and +0.53 pp for EuroLLM; unified pooled `ΣΔ/ΣB` values in `tables.md` are **+1.22 [+0.83, +1.64]** (BitNet) and **+0.47 [+0.04, +0.91]** (EuroLLM). For Qwen the relative loss explodes in both languages, and much more in Ukrainian (`R_pooled = +31.56 [+27.12, +35.95]` vs `R_mean = +31.99`, diff `0.43 pp > 0.1 pp`) [claim 2026-11-24-H3].
- NTREX-128, 24 complete articles at up to 1024 tokens: English is no longer spared (+1.90% for BitNet, +2.51% for EuroLLM). The gap persists: `[check]` draft quotes window-mean R = +1.53 pp [+1.09, +2.00] for BitNet and +1.43 pp for EuroLLM, whereas `claim 2026-11-24-b-H4` / `tables.md` pooled values are **+1.51 [+1.06, +2.01]** (BitNet) and **+1.38 [+0.96, +1.85]** (EuroLLM).
- Over five (`-> 11` in `[2026-12-17-H2-fi]`) languages the loss is ordered en < de < pl ≈ uk < bg for BitNet [claim 2026-11-24-b-H3]. Across all 10 non-English FLORES-200 languages (`S3+s4r32`), `R` spans +1.43 pp (`es`) to +2.32 pp (`bg`) in BitNet (with Finnish `fi` at +1.71 pp) and −0.00 pp (`es`) to +1.03 pp (`fi`) in EuroLLM [2026-12-17-H2-fi]. Latin-script Polish matches Cyrillic Ukrainian, so script is not the driver.

## 4.2 Values and the recent window carry the gap

Ablations on 12 paired FLORES windows (BitNet) [claim 2026-11-24-H4]:
- **Values carry the gap.** Quantizing only V reproduces 90% of D; only K, 39%.
- **Layers.** The first and last thirds of the network contribute 47% and 36%, the middle third 4%.
- **The recent INT8 window controls the gap almost entirely.** Without it D grows 4.5-fold (`[check]` baseline without window/r256 from `mechanism.md`, not tabulated verbatim in `claims.md` row `2026-11-24-H4`); with r = 128 it falls to 17% (CI includes 0), with r = 256 to 2%.
- **What is ruled out.**
  - The relative L2 error of quantized K and V is identical for the two languages (0.426 vs 0.426).
  - The attention mass on positions outside the sinks and the window is the same as well (44.4% vs 43.7% `[check]` order in draft is UK vs EN: `claims.md` `2026-11-24-H4` reports EN `43.65%` vs UK `44.38%`).
  - So neither noisier Ukrainian keys and values nor more long-range attention explains the gap.

## 4.3 A window defined in tokens is not language-neutral

A 32-token window covers fewer characters of Ukrainian text than of English.
- **Defining it in characters closes part of the gap.**
  - FLORES-32, BitNet: `[check]` draft quotes window-mean R falls from +1.26 to +0.98 pp at C = 120 and to +0.37 pp [+0.13, +0.62] at C = 240; unified pooled values in `tables.md` are **+1.22 -> +0.96 [+0.52, +1.39] -> +0.35 [+0.11, +0.59]** (`-21.9%` at `C=120`) [claim 2026-11-24-b-H1].
  - Five languages: C = 120 reduces the mean non-English R by 22% for BitNet and 35% for EuroLLM; for Ukrainian in EuroLLM by 71%, to +0.16 pp [−0.10, +0.39] [claim 2026-11-24-b-H3b].
- **Equal text coverage is still not enough for BitNet.** To reach English's relative loss, Ukrainian needs about 4.2× as many INT8 recent slots: 16 → 65 at a 0.5% target, i.e. +0.54 [+0.34, +0.70] bits per element at ctx 512. That is also 2.7–2.8× as many covered characters, whereas fertility alone predicts ×1.6–1.7 (`[check]` iso-loss FLORES section uses `mean(Δ/B)`, while NTREX cross-check uses pooled `ΣΔ/ΣB`) [claim 2026-11-25-coord-ISO, exploratory].
- **On NTREX the same comparison separates the models:**
  - BitNet: ×3.35 [1.70, ≥ 4];
  - EuroLLM: ×1.40 [1.17, 1.79], which is its fertility [claim 2026-11-25-coord-ISO, exploratory].
- On the bits axis, the character window and a larger token window lie on the same loss curve for Ukrainian. The character window is an allocation rule, not a better quantizer.

## 4.4 Fertility or fragility?

The extra nats on identical content decompose exactly into three terms [claim 2026-11-25-coord-DEC, exploratory]:
- **fertility:** more tokens at English's damage rate;
- **composition:** a different mix of token difficulty;
- **fragility:** more damage at equal difficulty.

The four evaluated models differ in kind:

| Model | Fertility | Fragility | Note |
|---|---|---|---|
| BitNet | ≈ 0 (`-9%..+15%`) | 122–158% of D | every language, both corpora; 97–103% on tokens with base NLL < 4 |
| EuroLLM | 16–46% | 49–115% (`-36%..+115%` in 10 non-EN langs) | a character window removes its Ukrainian fragility |
| Qwen | 42% | 47% | |
| SmolLM2-1.7B | 20% (`all`) / 24% (`b<4`) | 41% (`all`) / 79% (`b<4`) | `uninformative_control` (`κ_UK = 2.22 < 2.5`); `ratio_lt4 = 3.63×` [2026-12-17-H4] |

- **Composition offsets part of D in BitNet and EuroLLM.** Their non-English tokens fall into difficulty bins that lose less on average.
- **Matched difficulty gives the same picture.** At equal base NLL, a Ukrainian token in BitNet loses 4.77× `[check]` (draft rounded `4.8×` and CI `[4.1, 5.8]`; verified `matched_difficulty.md` gives **`4.77× [4.06, 5.63]`** `b<4`, all bins `4.79`) as much as an English one on NTREX; in EuroLLM `1.47× [1.30, 1.66]` (`b<4`, all bins `1.51`; draft rounded `1.5× [1.3, 1.7]`); cross-model difference `+3.30 [+2.62, +4.12]` (`b<4`; all bins `+3.28 [+2.56, +4.22]`; draft wrote `+3.3 [+2.6, +4.2]`) [claim 2026-11-25-coord-MD].
  - Within BitNet, across de, pl, uk, bg, this ratio follows the cost of content κ (Spearman 1.0) rather than fertility (0.8).
  - Qwen has the highest fertility (`φ=2.53`) and an intermediate κ, yet a ratio of only `1.79 [1.56, 2.08]` on FLORES-32 `b<4` (`[check]` draft wrote `1.6–1.8`).
- **Across all 11 FLORES-200 languages (10 non-EN, including `fi`) [claim 2026-12-17-H2-fi; coordinator note `results/2026-12-02_coordinator/H2_excess`]:**
  - Expanding from 4 to 10 non-EN languages reduces predictor collinearity to `VIF = 1.60` (BitNet) and `2.31` (EuroLLM).
  - **Per-token damage follows competence in both models.** On the matched-difficulty ratio (`ratio_lt4`, b < 4), BitNet yields `competence` (β_logκ = +0.97 [+0.84, +1.06], β_logφ = −0.16 [−0.33, +0.03]), and adding Finnish pushes EuroLLM from `collinear` (at 9 non-EN langs) to **`competence` as well** (β_logκ = +0.54 [+0.09, +0.80], β_logφ = −0.01 [−0.41, +0.54]). At almost equal fertility in BitNet, Czech (`φ 1.50, κ 2.79`) loses `8.88×` as much per token as English (`excess +0.111`), while French and Spanish (`φ 1.54–1.59, κ 1.64–1.79`) lose `4.49–4.90×` (`excess +0.066..+0.069`). Finnish (`fi`) reaches BitNet `ratio_lt4 = 7.06×` (`φ 1.99, κ 2.81, R = +1.71 pp`) and is EuroLLM's highest-disparity language (`φ 1.35, κ 1.23, R = +1.03 pp, ratio_lt4 = 1.85×, excess = +0.037`).
  - **Both factors govern total extra nats for identical content (`excess`, exploratory).** Fertility multiplies how many tokens are damaged, and competence sets the damage per token: BitNet gives **`both`** (β_logφ = +0.41 [+0.18, +0.62], β_logκ = +0.63 [+0.43, +0.79]), while EuroLLM gives `competence` (β_logκ = +0.54 [+0.23, +0.76], β_logφ = +0.08 [−0.23, +0.43]).
  - **R understates competence by construction.** Relative-loss disparity divides by base nats `B_L = κ_L · B_EN`: `R_L = excess_L / (κ_L · b̄_EN) + rel_EN · (1/κ_L − 1)` (checked numerically across all 10 non-EN languages to `< 5e-16 pp`). BitNet's OLS fit on `R` (β_logφ = +0.62 [+0.25, +0.90], β_logκ = +0.30 [−0.08, +0.60]) is therefore not causal evidence that "tokenization drives R", while `fragility / N_EN` embeds `φ_L` and gives `both` (β_logφ = +0.17 [+0.01, +0.35], β_logκ = +0.83 [+0.69, +0.93]).
  - **EuroLLM.** Even across κ ∈ [1.08, 1.32], completing the 11-language set (`+ fi`) yields **`competence`** across all four responses (`R`: β_logκ = +0.42 [+0.05, +0.68]; `ratio_lt4`: +0.54 [+0.09, +0.80]; `fragility`: +0.82 [+0.53, +0.98]; `excess`: +0.54 [+0.23, +0.76]).
- **Full-precision control (`H4`, SmolLM2-1.7B, FLORES-32) and remaining open question [claim 2026-12-17-H4]:**
  - On `FLORES-32` (`N=32`, `ctx=1024`, `B=1` eager parity `0.000e+00`), `SmolLM2-1.7B` shows high fertility (`φ_UK = 3.921 [3.808, 4.036]`) and `κ_UK = 2.224 [2.146, 2.301]`. Because `κ_UK < 2.5`, the **pre-registered verdict is strictly `uninformative_control`**. `[TODO: SmolLM2-1.7B NTREX-24 run deferred past the 2026-12-17 08:30 cutoff because 24 trimmed articles at ctx=2048 require ~10–14 h on CPU]`.
  - Descriptively, `tenzo_int8` stays near-lossless (`R = +0.04 [-0.02, +0.09] pp`, `D = +0.63 [+0.08, +1.17]`), whereas `S3+s4r32` produces `R = +7.63 [+6.75, +8.56] pp` (`EN +1.24%`, `UK +8.86%`, `D = +98.76 [+89.06, +108.67]`) and `ratio_lt4 = 3.631 [3.010, 4.520]`, lying cleanly between EuroLLM (`1.604`, `SmolLM2 − EuroLLM = +2.027 [+1.138, +2.930]`, `P(<=0)=0.0002`) and BitNet (`7.489`, `BitNet − SmolLM2 = +3.858 [+1.999, +7.301]`, `P(<=0)=0.0000`). Evaluating a full-precision model with `κ_UK ≥ 2.5` remains open.

## 4.5 Context length: concatenation, not language

At 2048 tokens, the ternary penalty grew with position for Ukrainian but not for English. The Ukrainian windows were concatenations of short documents.
- With equally long single documents the growth disappears in both languages.
- With concatenated documents it appears in both.

So the positional effect belongs to multi-document (RAG-like) contexts, not to a language [claim 2026-11-24-H1b].

## 4.6 Practice

- **Bits (`T51` V-bits Pareto & iso-loss on FLORES-32 BitNet) [claim 2026-12-17-H3]:**
  - Varying V precision (`S3V2/V3/V4+s4r32`) while keeping K ternary against bit-matched K INT4 (`S13+s4r32`) and character-window `S3+s4cC`: at **identical effective bits** (`4.039` `r_eff`; `4.058` `@512`), `S3V4` (`R = +0.50 [+0.14, +0.85] pp`, `D = +8.37 [+3.55, +13.23]`) cuts disparity by **59.8%** relative to `S13` (`R = +1.23 [+1.00, +1.47] pp`, `D = +20.95 [+17.49, +24.54]`), a paired reduction of `R(S13) − R(S3V4) = +0.737 [+0.450, +1.015] pp` (`P(<=0) = 0.0000`).
  - Increasing V bits alone (`S3V2` `3.105b` `R = +1.09 pp`, `S3V3` `3.572b` `+0.58 pp`, `S3V4` `4.039b` `+0.50 pp`) sits inside the Pareto frontier: the lowest `R` at `≤ 3.5` bits remains character-window `S3 C240` (`3.159` bits, `R = +0.35 [+0.11, +0.59] pp`; `R(S3V4) − R(C240) = +0.149 [-0.183, +0.478] pp`).
  - On iso-loss (`mean(Δ/B)`), `char_C` closes the UK tax at `+0.272 / +0.365 / +0.536` bits (`1.00% / 0.75% / 0.50%`), beating the `v_bits` family (`+0.475 / +0.645` / censored `56%` at `0.50%`).
- **Calibration.** One clip-calibration table fitted on mixed EN+UK data matches language-specific tables and transfers out of domain [claims 2026-11-23-H1-sim, 2026-11-24-H2].
- **Runtime.** The C++ runtime reproduces the simulator: ternary + α gives ×1.037 (EN) and ×1.116 (UK) at 512 tokens (`[check]` verified claim `2026-11-23-H1-eng` reports `1.0365` and `1.1162`), ×1.038 (`1.0381`) and ×1.164 (`1.1643`) at 2048; CIs against the simulator contain 1 [claims 2026-11-23-H1-eng, 2026-11-23-H3]. Under clean idle conditions on a 2-P-core i3-1215U (4 threads, powersave; 6/6 valid items) `ternary_rot` decodes at 24.2 (pp128) and 22.2 (pp512) tok/s, against 24.6 and 23.3 for INT8 KV (n = 3, indicative). Tenzo decodes BitNet at 24.5 tok/s, versus 14.9 for bitnet.cpp with its released i2_s model (`KV q8_0`, `@pp128`). About 1.4× (`1.39×`) of this 1.65× difference comes from Tenzo's INT8 LM head: 0.85 vs 1.18 GB read per token, at +0.3% PPL — not from ternary kernels being 1.65× faster. Batched prefill is at parity, ~51–54 tok/s [claims 2026-11-26-B1, 2026-12-02-coord-B2, 2026-12-17-B2].
- **ARM (Raspberry Pi 4B).** Under clean pinned execution on `rpi4` (4 × Cortex-A72, NEON, no dotprod; `13/13` planned P1 items `valid`, `throttled=0x0`, `2147.50 MHz`, `swap Δ=0`, cross-day retest within `≤ 0.23%`), Tenzo running via an **untuned AVX2→NEON compatibility translation** (`simd_arm_compat.h`) decodes `int8_fused` at `3.51 [0.01]` (`pp128`) and `3.35 [0.02]` (`pp512`) tok/s vs `3.22 [0.01]` and `3.06 [0.00]` tok/s for native ARM `bitnet.cpp` (`i2_s`, `KV q8_0`), while native `bitnet.cpp` prefills ~`2.9×` faster (`14.48` vs `5.02` tok/s sequential / `6.20` batched) and Tenzo `lut` (`4.03` tok/s) beats translated `i2s` (`3.51` tok/s) [claim 2026-12-17-RPI4-P1]. Paired `B2-ARM` STREAM-Lite (`triad 4T = 4.004 [0.025] GB/s`) + 1T/2T/4T scaling (`pp16, tg64`) explains why the observed 4T decode ratio is `1.119×` (`3.59 / 3.21 tok/s`) rather than the `1.385×` bytes prediction (`0.8516` vs `1.1794 GB/tok`): native `bitnet.cpp` already saturates LPDDR4 at 2T (`1.97 → 3.34 → 3.21 tok/s`, implied `3.79 GB/s = 0.95× triad` → **`memory-bound`**), whereas Tenzo scales `1.47×` from 2T→4T (`1.37 → 2.45 → 3.59 tok/s`, implied `3.06 GB/s = 0.76× triad` → **`mixed`**) [claim 2026-12-17-RPI4-B2]. In the equal-bytes `B2-q8` control (`token_embd` requantized `F16 → Q8_0`, `0.8716 GB/tok`, `331/331` non-embedding tensors byte-identical, identical `G6` output), native NEON `bitnet.cpp` stays strictly **`memory-bound`** (`2.81 → 4.40 → 4.10 tok/s` at `pp=16`, `3.57 GB/s = 0.89× triad`; `+28.5%` decode at `pp=128` `KV q8_0`: `4.14` vs `3.22 tok/s`, `RSS 923.7` vs `1217.1 MB`) and outperforms Tenzo's AVX2→NEON port on matched bytes (`0.849×` `@pp=128`, `0.877×` `@pp=16` vs `1.024×` if both were memory-bound), confirming compute overhead in the untuned Tenzo ARM translation [claim 2026-12-17-RPI4-B2Q8]. In T06 attention ablation (`4T`, `T=32K`, `32Q/8KV`), direct packed ternary KV matches INT8 direct (`80.16` vs `77.82 ms`, `d/c=1.030`, `3.2×` faster than FP32 direct `259.54 ms`) at `55 MB` vs `389 MB` RSS [claim 2026-12-17-RPI4-P3]. On `EN16`/`UK32` engine parity (`ARM/x86`), `EN16` and `UK32 int8_fused` pass (`0.9994–1.0004`, CIs within `[0.995, 1.005]`), and disparity ratios match (`EN16 1.0375` vs `1.0365`; `UK32 1.1184` vs `1.1162`), while `UK32 ternary_rot+α` (`1.0018 [0.9973, 1.0061]`) misses the upper CI bound `1.005` (`rozходиться` formally due to `±1.26%` per-window ternary rounding variance) [claim 2026-12-17-RPI4-P2].
