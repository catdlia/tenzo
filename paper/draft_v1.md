# KV-Cache Quantization Is Not Language-Neutral: Evidence from Parallel Corpora

> _Assembled working draft (`paper/draft_v1.md`, 2026-12-17) stitched from `intro_draft.md`, `method_draft.md`, `results_draft.md`, and `discussion_draft.md` without rewriting prose. Section numbering is unified (`§1`–`§6`), and table/figure cross-references align with `results/paper/tables.{md,tex}` (`Tables 1–8`) and `results/**/*.png` (`Figures 1–9`). Citation `[key]` placeholders map via `paper/related_work.md`. Owner decides final Abstract/Intro thesis framing (`§1` `[TODO H2]`/`[TODO H4]`)._

## Abstract

Low-bit KV-cache quantization is usually validated on English perplexity. We ask what it costs other languages when the content is held fixed. We use two parallel corpora (FLORES-200 and NTREX-128) and three models: the natively ternary BitNet b1.58 2B4T and the full-precision EuroLLM-1.7B and Qwen2.5-1.5B.

An INT8 cache is essentially lossless. A 2.9-bit ternary cache with Hadamard rotation and an INT8 recent window is not language-neutral: on identical content, Ukrainian loses more relative log-likelihood than English in all three models. For BitNet and EuroLLM the gap is 0.5–1.5 percentage points; Qwen degrades severely in both languages. The gap is larger for languages that need more tokens for the same text.

Ablations locate the gap in the value cache and in the recent window. An exact decomposition of the extra loss shows that what drives it depends on the model:
- **EuroLLM:** a third to a half of the gap is simply the larger number of tokens, and defining the recent window in characters rather than tokens removes most of the rest.
- **BitNet**, which models Ukrainian far less well: nearly all of the gap is per-token fragility at equal difficulty. No window definition removes it; reaching English's loss takes about four times as many full-precision cache slots.

We release the evaluation code and per-token scores.

## 1. Introduction

**Context.**
- On edge devices, decoding a language model is limited by memory traffic, and at long context the key-value (KV) cache becomes the dominant consumer of both memory and bandwidth.
- Quantizing the cache to a few bits per element is therefore one of the most effective levers for local inference, and many methods now reach 2–4 bits with small perplexity changes [KIVI; KVQuant; CQ; KVLinC].
- **These evaluations are almost entirely English:** WikiText-2, C4 and English LongBench tasks. A cache policy that is "lossless on average" may not be lossless for every language that uses it.

**Why the gap is plausible, and what is missing.**
- *Weight* quantization is already known to hurt non-English text more, especially in non-Latin scripts [Marchisio et al. 2024; LCD 2026], although not universally [k-quant study 2025].
- Tokenizers split many languages into far more tokens than English for the same content [Petrov et al. 2023; Arnett et al. 2024].
- KV-cache policies are usually defined in tokens: a fixed number of sink tokens, a fixed window of recent tokens kept at high precision, budgets and evictions counted in tokens. A token-defined policy therefore gives a high-fertility language less text at high precision.
- Whether KV-cache quantization is language-neutral has, to our knowledge, not been measured on content-matched text.

**Approach.** We measure it with a simple protocol.
- Every comparison is made on **parallel text**, so both languages carry the same content.
- We report the extra negative log-likelihood (in nats) that the cache causes for that content, the relative loss, and their differences between languages. This sidesteps the units problem of comparing per-token, per-character or per-byte perplexities across tokenizers: for one of our models, bits-per-character and bits-per-byte disagree on the sign of the gap.
- We use a natively ternary model, BitNet b1.58 2B4T [BitNet 2B4T], whose weights are already ~1.6 bits, so the KV cache is the main remaining target for compression. It is evaluated through an independent fp32 re-implementation. EuroLLM-1.7B and Qwen2.5-1.5B serve as full-precision comparisons.

**Findings.**
1. An INT8 cache is lossless in every model and language we test (with a small exception for Qwen). The best ternary scheme we found (2.9 bits per element) costs Ukrainian more than English on identical content, in all three models and on both corpora. Across English, German, Polish, Ukrainian and Bulgarian the loss follows fertility.
2. The gap lives in the **value** cache and in the **recent window**. Quantizing only values reproduces 90% of it. A 128-token INT8 window removes most of it on short windows, and about half of it on 1,000-token articles.
3. Its anatomy differs by model:
   - **EuroLLM** knows Ukrainian well. Part of its gap is the larger token count, and the rest disappears when the recent window is defined in characters.
   - **BitNet** knows Ukrainian much less well (it spends 2.9× as many nats as on English for the same content). Nearly all of its gap is fragility at equal per-token difficulty, which a character-defined window barely touches.
4. `[TODO H2]` Across 11 languages, … `[TODO H4]` A full-precision model with similarly weak Ukrainian …

**Contributions.**
- (i) A paired, content-matched protocol for measuring language disparity of cache compression, including an exact decomposition of the extra loss into fertility, difficulty composition and per-token fragility.
- (ii) Evidence of the disparity across three models, two corpora and five (`[TODO]` eleven) languages.
- (iii) A mechanism: values and token-defined windows, with a model-dependent share of fragility.
- (iv) Practical guidance: define cache budgets per language or in characters; spend extra bits on values; evaluate cache quantization on parallel multilingual text. All of it is reproduced in a CPU runtime whose ternary cache matches the simulator.

## 2. Related work

**KV-cache quantization.**
- Methods quantize keys and values to 1–4 bits with per-channel or per-token groups and outlier handling [KIVI; KVQuant], use rotations to spread outliers [KVLinC; QuaRot `[check]`], and keep a small high-precision window of recent tokens [KIVI; CQ].
- Ternary-native models motivate even lower budgets; BitNet a4.8 supports a 3-bit cache [BitNet a4.8].
- Evaluation is dominated by English perplexity and English long-context suites.
- Closest to our question:
  - KV-CoRE [KV-CoRE] measures the low-rank compressibility of KV caches across languages and finds strong cross-lingual variation. It studies rank, not quantization error, and does not hold content fixed.
  - Work on eviction shows that a uniform cache budget is not neutral across the parts of a prompt [Pitfalls of KV compression]. We show the analogous effect across languages.

**Multilingual effects of quantization.**
- Quantizing weights and activations degrades non-English and especially non-Latin-script languages more [Marchisio et al. 2024]. The same holds for low-bit weight PTQ in machine translation [Uneven impact of PTQ in MT].
- At 3 bits, the degradation for non-English text in sub-4B models is two to four times larger than for English [LCD 2026].
- Calibrating on the target language helps [Calibrating beyond English].
- Moderate k-quantization of a 70B model shows no disproportionate harm [k-quant study 2025]. This is a reminder that the effect depends on bit width and model.
- Our work moves the question from weights to the cache. There the relevant budgets (windows, sinks, groups) are defined in tokens.

**Tokenization disparity.**
- The same content can cost several times more tokens in one language than in another [Petrov et al. 2023], and byte counts differ as well [Arnett et al. 2024].
- These premiums are usually discussed as cost and context-length problems. We show they also change how much of a cache policy's high-precision budget a language receives.

**Ternary LLMs and runtimes.**
- BitNet b1.58 and its 2B4T release [BitNet b1.58; BitNet 2B4T] and open ternary suites [Spectra/TriLM] make ~1.6-bit weights practical; CPU runtimes execute them efficiently [bitnet.cpp].
- A recent runtime consumes signed-digit KV caches with the same lookup tables as the ternary weights [LUT signed-digit KV 2026], which makes a ternary cache a natural next step. Our results describe what such a cache costs per language.

## 3. Method and experimental setup

### 3.1 Models

- **BitNet b1.58 2B4T.** Ternary weights, 8-bit per-token absmax activations, 30 layers, 20 query and 5 key-value heads, head dimension 128.
  - We do not evaluate it through an inference engine. Instead we use an independent fp32 re-implementation written from the Hugging Face model code ("golden", `tools/reference/golden_bitnet.py`).
  - The golden reproduces HF's bf16 implementation up to bf16 rounding on first-step logits [claim T28; `[check]` the exact agreement numbers before quoting them].
  - All KV-quantization effects for BitNet are measured inside this reference.
- **Full-precision comparison models.** EuroLLM-1.7B (`head_dim=64`), Qwen2.5-1.5B (`head_dim=128`), and SmolLM2-1.7B (`head_dim=64`), run with HF transformers (`bfloat16` checkpoint -> per-layer `float32` compute in `tools/reference/second_model_kv.py`).
  - A patched eager-attention function receives post-RoPE K and V and applies the same quantizers as the golden path, with Hadamard dimension parametrized dynamically by `head_dim` (`tools/reference/kv_ptq.py` [fee0246]).
  - A check is run that the patch without quantization reproduces HF's own eager attention (`max_abs_lp_diff`, B=1 parity).
  - SmolLM2-1.7B evaluated on FLORES-32 at `ctx=1024` (`[2026-12-17-H4]`); `[TODO: SmolLM2 NTREX-24 deferred due to ~10–14 h CPU runtime past 08:30 cutoff, requiring aligned sentence trimming to fit ctx=2048]`.

### 3.2 KV-cache quantization

All schemes act on post-RoPE keys and on values, per layer and KV head, on vectors x ∈ ℝ^128. Quantization of token t uses only token t, so causality is preserved (`tools/reference/kv_ptq.py`).

- **INT8.** Per-token absmax scaling to [−127, 127], rounding half away from zero. 8 bits plus an fp16 scale per vector (8.125 bits per element).
- **S3 (main ternary scheme).**
  - A fixed randomized Hadamard rotation R is applied first, so the reconstruction is x̂ = Q(xR)Rᵀ.
  - Then a ternary code per group of 32 elements: threshold 0.7·mean|x| (TWN), least-squares scale on the support.
  - Stored as 2-bit codes plus an fp16 scale per group: 2.5 bits per element.
- **Cache policy.** Four attention-sink tokens and a recent window are kept in INT8; all other positions use S3. We compare two definitions of the recent window:
  - a *token-defined* window: the last r tokens;
  - a *character-defined* window: all tokens whose text span lies within the last C characters, computed from tokenizer offsets.

  We write S3+s4r32 for 4 sinks and r = 32, and S3+s4cC for the character variant.
- **Comparators and ablations.**
  - S13: K as asymmetric INT4 with g = 32; V as least-squares-optimal ternary with rotation.
  - K-only and V-only variants, in which the other tensor stays INT8.
  - S3 restricted to one third of the layers.
  - V with 2-bit, 3-bit, or 4-bit asymmetric g=32 + Hadamard (`S3V2/S3V3/S3V4`) while K stays ternary (`S3V4` matches `S13` bits per element exactly `[2026-12-17-H3]`).
- **Effective bits.** Bits per element are (n₈·8.125 + (T − n₈)·b)/T, where n₈ is the number of INT8 positions (sinks plus active recent slots) and b the bits of the main scheme (`[check]` `tools/reference/kv_ptq.py` also includes `fp16` zero-points for asymmetric schemes (`int2_rot`, `int4_g32`, `S13`) and accounts for the trailing incomplete group `incomplete_group_mask`, keeping average `15.5` tokens in INT8). We report them at a standardized context of 512 and asymptotically (T → ∞).
- **Engine check.** The same S3+s4r32 scheme is implemented in the Tenzo C++ runtime (`ternary_rot`). There it reproduces the simulator: the confidence interval of the PPL ratio contains 1 at contexts 512 and 2048 [claims 2026-11-23-H1-eng, 2026-11-23-H3].

### 3.3 Optional clip calibration

Static clip multipliers α ∈ [0.5, 1.5] per layer, KV head and 32-group are fitted layer by layer (`tools/reference/kv_calib.py`).
- The objective is the local attention-output error, with ternary codes fixed (straight-through estimator).
- Model weights are untouched and causality is unchanged.
- We fit one table on a mixed EN+UK calibration set and evaluate it in and out of domain [claims 2026-11-23-H1-sim, 2026-11-24-H2].

### 3.4 Parallel evaluation data

Comparing per-token NLL across languages is confounded by tokenization and by text difficulty. We therefore evaluate on **content-matched** text:

- **FLORES-200 devtest.**
  - Windows are runs of consecutive sentences. Sentences are added while the longest tokenization of the window, across all models of the comparison, stays at or below 511 scored tokens (`[check]` `H2` reuses `flores5_meta.json` boundaries and evaluates `10` languages under `<= 1023` scored tokens, reaching `605` BitNet / `523` EuroLLM tokens on high-fertility languages).
  - Each window has identical content in every language and for every model.
  - Two sets: 32 EN/UK windows (three tokenizers), and 48 windows over sentences 209–633 for all 11 languages: en, de, pl, uk, bg (`2026-11-24-b-H3`), fr, cs, hu, el, es (`2026-11-26-H2`), and fi (`2026-12-17-H2-fi`).
- **NTREX-128** (newstest2019 EN→UK). 24 complete articles of at most 1023 tokens: coherent long-form text rather than sentence concatenations.
- **Leakage control.** Every evaluation window shares no 32-gram with the calibration windows or with any other evaluation set. Raw text is not redistributed; scripts rebuild the windows from the official archives (sha256 recorded).

### 3.5 Metrics

For window w in language L:
- B_w = −Σ log p_base is the base NLL in nats;
- Δ_w = Σ (log p_base − log p_scheme) is the extra NLL caused by the KV scheme.

On parallel text, totals over the same content are directly comparable across languages.

- **Disparity.**
  - D = Δ_UK − Δ_EN: extra nats for identical content.
  - rel_L = ΣΔ / ΣB: relative loss. One earlier analysis averaged per-window ratios; see the note in the iso-loss report.
  - R = rel_UK − rel_EN, in percentage points.
  - excess_L = (ΣΔ_L − ΣΔ_EN) / N_EN: extra nats for the same content per English token (exploratory, added after the 10-language results). Unlike R it is not divided by B_L = κ_L·B_EN, so a competence effect on the damage is not cancelled; R_L = excess_L/(κ_L·b̄_EN) + rel_EN·(1/κ_L − 1).
- **Language descriptors** (same content, per model).
  - Fertility φ_L = tokens_L / tokens_EN.
  - Cost of content κ_L = B_L / B_EN: how many more nats the model spends on the same content. We use it as a proxy for the model's competence in L.
- **Damage at matched difficulty** (`scripts/analyze_matched_difficulty.py`).
  - Tokens are binned by base NLL b = −log p_base (edges 0, 0.05, 0.3, 1, 2, 4, 7, ∞).
  - The language's mean Δ per bin is reweighted to the English bin distribution of the same corpus and model.
  - We report the difference and the ratio to English, plus a variant restricted to b < 4. In the highest-surprise tail, quantization noise lowers NLL by flattening the distribution.
- **Iso-loss budget** (`scripts/analyze_iso_loss_bits.py`).
  - For a target relative loss, this is the smallest INT8 window (in tokens, covered characters and effective bits) at which each language reaches the target.
  - It is found by linear interpolation along a family of window sizes. The ratio of UK to EN slots is the transferable quantity.
- **Statistics.**
  - Paired window bootstrap with 10,000 resamples and seed 0; percentile 95% intervals.
  - Windows are aligned across languages, schemes and models within a corpus, so all comparisons resample the same window ids jointly.
  - Decision rules were written down before each run (`## Plan` sections in the run reports). Analyses posed after seeing the data are labelled exploratory.

### 3.6 Scope

- We measure next-token NLL only; no downstream task accuracy (`[TODO: downstream long-context or parallel QA check, e.g. OneRuler, not run]`).
- All quantization is post-training: no KV-aware fine-tuning.
- Evaluated models: one ternary model and three full-precision models of 1.5–2B parameters (`SmolLM2-1.7B` evaluated on FLORES-32 in `[2026-12-17-H4]`; multilingual FLORES set spans all `11` languages `[2026-12-17-H2-fi]`).

## 4. Results

### 4.1 The gap exists on content-matched text

_See Tables 1–6 (`results/paper/tables.{md,tex}`)._

**INT8 KV is essentially lossless in every model and language we test**, with one exception: Qwen2.5-1.5B, which shows a small INT8 penalty [claims 2026-11-24-H3, 2026-11-24-b-H4].

**With a ternary cache (S3+s4r32, 2.9 bits per element at 512 tokens), Ukrainian loses more than English on identical content in all three models.**
- FLORES-200, 32 windows: `[check]` draft quotes window-mean R = +1.26 pp [+0.85, +1.68] for BitNet and +0.53 pp for EuroLLM; unified pooled `ΣΔ/ΣB` values in `tables.md` are **+1.22 [+0.83, +1.64]** (BitNet) and **+0.47 [+0.04, +0.91]** (EuroLLM). For Qwen the relative loss explodes in both languages, and much more in Ukrainian (`R_pooled = +31.56 [+27.12, +35.95]` vs `R_mean = +31.99`, diff `0.43 pp > 0.1 pp`) [claim 2026-11-24-H3].
- NTREX-128, 24 complete articles at up to 1024 tokens: English is no longer spared (+1.90% for BitNet, +2.51% for EuroLLM). The gap persists: `[check]` draft quotes window-mean R = +1.53 pp [+1.09, +2.00] for BitNet and +1.43 pp for EuroLLM, whereas `claim 2026-11-24-b-H4` / `tables.md` pooled values are **+1.51 [+1.06, +2.01]** (BitNet) and **+1.38 [+0.96, +1.85]** (EuroLLM).
- Over five (`-> 11` in `[2026-12-17-H2-fi]`) languages the loss is ordered en < de < pl ≈ uk < bg for BitNet [claim 2026-11-24-b-H3]. Across all 10 non-English FLORES-200 languages (`S3+s4r32`), `R` spans +1.43 pp (`es`) to +2.32 pp (`bg`) in BitNet (with Finnish `fi` at +1.71 pp) and −0.00 pp (`es`) to +1.03 pp (`fi`) in EuroLLM [2026-12-17-H2-fi]. Latin-script Polish matches Cyrillic Ukrainian, so script is not the driver.

### 4.2 Values and the recent window carry the gap

_See Figure 1 (`results/2026-11-24_agent2/H4/mechanism.png`)._

Ablations on 12 paired FLORES windows (BitNet) [claim 2026-11-24-H4]:
- **Values carry the gap.** Quantizing only V reproduces 90% of D; only K, 39%.
- **Layers.** The first and last thirds of the network contribute 47% and 36%, the middle third 4%.
- **The recent INT8 window controls the gap almost entirely.** Without it D grows 4.5-fold (`[check]` baseline without window/r256 from `mechanism.md`, not tabulated verbatim in `claims.md` row `2026-11-24-H4`); with r = 128 it falls to 17% (CI includes 0), with r = 256 to 2%.
- **What is ruled out.**
  - The relative L2 error of quantized K and V is identical for the two languages (0.426 vs 0.426).
  - The attention mass on positions outside the sinks and the window is the same as well (44.4% vs 43.7% `[check]` order in draft is UK vs EN: `claims.md` `2026-11-24-H4` reports EN `43.65%` vs UK `44.38%`).
  - So neither noisier Ukrainian keys and values nor more long-range attention explains the gap.

### 4.3 A window defined in tokens is not language-neutral

_See Figures 2–4 (`char_window_coverage.png`, `multilang_char_window.png`, `iso_loss_bits.png`) and Table 5–6._

A 32-token window covers fewer characters of Ukrainian text than of English.
- **Defining it in characters closes part of the gap.**
  - FLORES-32, BitNet: `[check]` draft quotes window-mean R falls from +1.26 to +0.98 pp at C = 120 and to +0.37 pp [+0.13, +0.62] at C = 240; unified pooled values in `tables.md` are **+1.22 -> +0.96 [+0.52, +1.39] -> +0.35 [+0.11, +0.59]** (`-21.9%` at `C=120`) [claim 2026-11-24-b-H1].
  - Five languages: C = 120 reduces the mean non-English R by 22% for BitNet and 35% for EuroLLM; for Ukrainian in EuroLLM by 71%, to +0.16 pp [−0.10, +0.39] [claim 2026-11-24-b-H3b].
- **Equal text coverage is still not enough for BitNet.** To reach English's relative loss, Ukrainian needs about 4.2× as many INT8 recent slots: 16 → 65 at a 0.5% target, i.e. +0.54 [+0.34, +0.70] bits per element at ctx 512. That is also 2.7–2.8× as many covered characters, whereas fertility alone predicts ×1.6–1.7 (`[check]` iso-loss FLORES section uses `mean(Δ/B)`, while NTREX cross-check uses pooled `ΣΔ/ΣB`) [claim 2026-11-25-coord-ISO, exploratory].
- **On NTREX the same comparison separates the models:**
  - BitNet: ×3.35 [1.70, ≥ 4];
  - EuroLLM: ×1.40 [1.17, 1.79], which is its fertility [claim 2026-11-25-coord-ISO, exploratory].
- On the bits axis, the character window and a larger token window lie on the same loss curve for Ukrainian. The character window is an allocation rule, not a better quantizer.

### 4.4 Fertility or fragility?

_See Figures 5–7 (`matched_bins.png`, `decomposition.png`, `fertility_vs_competence.png`) and Table 5–6._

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

### 4.5 Context length: concatenation, not language

_See Figure 8 (`results/2026-11-24_agent2/H1b/long_vs_concat_2048.png`)._

At 2048 tokens, the ternary penalty grew with position for Ukrainian but not for English. The Ukrainian windows were concatenations of short documents.
- With equally long single documents the growth disappears in both languages.
- With concatenated documents it appears in both.

So the positional effect belongs to multi-document (RAG-like) contexts, not to a language [claim 2026-11-24-H1b].

### 4.6 Practice

_See Figure 9 (`results/2026-12-17_agent2/H3/pareto_bits_disparity.png`) and Tables 3, 5, 7, 8._

- **Bits (`T51` V-bits Pareto & iso-loss on FLORES-32 BitNet) [claim 2026-12-17-H3]:**
  - Varying V precision (`S3V2/V3/V4+s4r32`) while keeping K ternary against bit-matched K INT4 (`S13+s4r32`) and character-window `S3+s4cC`: at **identical effective bits** (`4.039` `r_eff`; `4.058` `@512`), `S3V4` (`R = +0.50 [+0.14, +0.85] pp`, `D = +8.37 [+3.55, +13.23]`) cuts disparity by **59.8%** relative to `S13` (`R = +1.23 [+1.00, +1.47] pp`, `D = +20.95 [+17.49, +24.54]`), a paired reduction of `R(S13) − R(S3V4) = +0.737 [+0.450, +1.015] pp` (`P(<=0) = 0.0000`).
  - Increasing V bits alone (`S3V2` `3.105b` `R = +1.09 pp`, `S3V3` `3.572b` `+0.58 pp`, `S3V4` `4.039b` `+0.50 pp`) sits inside the Pareto frontier: the lowest `R` at `≤ 3.5` bits remains character-window `S3 C240` (`3.159` bits, `R = +0.35 [+0.11, +0.59] pp`; `R(S3V4) − R(C240) = +0.149 [-0.183, +0.478] pp`).
  - On iso-loss (`mean(Δ/B)`), `char_C` closes the UK tax at `+0.272 / +0.365 / +0.536` bits (`1.00% / 0.75% / 0.50%`), beating the `v_bits` family (`+0.475 / +0.645` / censored `56%` at `0.50%`).
- **Calibration.** One clip-calibration table fitted on mixed EN+UK data matches language-specific tables and transfers out of domain [claims 2026-11-23-H1-sim, 2026-11-24-H2].
- **Runtime.** The C++ runtime reproduces the simulator: ternary + α gives ×1.037 (EN) and ×1.116 (UK) at 512 tokens (`[check]` verified claim `2026-11-23-H1-eng` reports `1.0365` and `1.1162`), ×1.038 (`1.0381`) and ×1.164 (`1.1643`) at 2048; CIs against the simulator contain 1 [claims 2026-11-23-H1-eng, 2026-11-23-H3]. Under clean idle conditions on a 2-P-core i3-1215U (4 threads, powersave; 6/6 valid items) `ternary_rot` decodes at 24.2 (pp128) and 22.2 (pp512) tok/s, against 24.6 and 23.3 for INT8 KV (n = 3, indicative). Tenzo decodes BitNet at 24.5 tok/s, versus 14.9 for bitnet.cpp with its released i2_s model (`KV q8_0`, `@pp128`). About 1.4× (`1.39×`) of this 1.65× difference comes from Tenzo's INT8 LM head: 0.85 vs 1.18 GB read per token, at +0.3% PPL — not from ternary kernels being 1.65× faster. Batched prefill is at parity, ~51–54 tok/s [claims 2026-11-26-B1, 2026-12-02-coord-B2, 2026-12-17-B2].
- **ARM (Raspberry Pi 4B).** On `rpi4` (4 × Cortex-A72, NEON, no dotprod; `13/13` valid P1 items, `throttled=0x0`, `2147.50 MHz`, retest within `≤ 0.23%`), Tenzo running via an **untuned AVX2→NEON compatibility translation** decodes `int8_fused` at `3.51` (`pp128`) and `3.35` (`pp512`) tok/s vs `3.22` and `3.06` tok/s for native ARM `bitnet.cpp` (`i2_s`, `KV q8_0`), while native `bitnet.cpp` prefills ~`2.9×` faster (`14.48` vs `5.02` tok/s) and Tenzo `lut` (`4.03` tok/s) beats translated `i2s` (`3.51` tok/s) [2026-12-17-RPI4-P1]. `B2-ARM` (`triad 4T = 4.004 GB/s`, `pp16, tg64`) shows native `bitnet.cpp` saturates LPDDR4 by 2T (`1.97 → 3.34 → 3.21 tok/s`, `3.79 GB/s = 0.95× triad`, **`memory-bound`**) while Tenzo scales `1.47×` from 2T→4T (`1.37 → 2.45 → 3.59 tok/s`, `3.06 GB/s = 0.76× triad`, **`mixed`**), yielding an observed 4T decode ratio of `1.119×` vs the `1.385×` bytes prediction [2026-12-17-RPI4-B2]; in the matched-bytes `B2-q8` control (`token_embd -> Q8_0`, `0.8716 GB/tok`, `331/331` non-embedding tensors byte-identical), native NEON `bitnet.cpp` remains `memory-bound` (`4.40` at 2T / `4.10 tok/s` at 4T, `0.89× triad`; `4.14 tok/s` `KV q8_0` `@pp128`) and beats Tenzo compat (`0.849–0.877×`, `RSS 923.7` vs `909.9 MB`), confirming compute overhead in the untuned AVX2→NEON translation [2026-12-17-RPI4-B2Q8]. In T06 (`4T`, `32Q/8KV`, `T=32K`), packed ternary KV cuts latency `3.2×` vs FP32 direct (`80.16` vs `259.54 ms`) and RSS `7.1×` (`55` vs `389 MB`) [2026-12-17-RPI4-P3]. On `EN16`/`UK32`, `ternary_rot+α/int8` disparity ratios match (`1.0375` vs `1.0365`; `1.1184` vs `1.1162`) and `3/4` per-mode gates pass (`UK32 ternary_rot+α` CI `1.0018 [0.9973, 1.0061]` misses `hi ≤ 1.005`, yielding formal `розходиться`) [2026-12-17-RPI4-P2].

## 5. Discussion

### 5.1 What the disparity is

Low-bit KV caches are usually judged by one perplexity number on English. On parallel text, the same cache costs other languages more nats for the same content. This holds in all evaluated models (BitNet, EuroLLM, Qwen2.5, and SmolLM2-1.7B on FLORES-32) and on two corpora, and INT8 is the only setting that is neutral (except in Qwen) [2026-11-24-H3, 2026-11-24-b-H4, 2026-12-17-H4].

The extra loss has two sources that compound:

- **How many tokens are damaged.**
  - A high-fertility language spreads the same content over more tokens, and each of them passes through the quantized cache.
  - A recent window defined in tokens covers less of its text. For a model that knows the language, this is most of the story: in EuroLLM, a window defined in characters removes about 70% of the Ukrainian gap, and the iso-loss slot ratio on NTREX (×1.40) equals its fertility [2026-11-24-b-H3b, 2026-11-25-coord-ISO].
- **How much each token is damaged.**
  - At the same base difficulty, a token in a language the model knows poorly loses several times more. Across all ten non-English FLORES-200 languages (including Finnish), `ratio_lt4` follows the model's cost of content κ — not fertility — in **both** models (BitNet β_logκ = +0.97 [+0.84, +1.06], β_logφ = −0.16 [−0.33, +0.03]; EuroLLM β_logκ = +0.54 [+0.09, +0.80], β_logφ = −0.01 [−0.41, +0.54]). Czech and Spanish have nearly the same fertility, yet Czech loses twice as much per token [2026-12-17-H2-fi; coordinator note `H2_excess`].
  - No definition of the window removes this part. Only more bits reduce it [2026-11-25-coord-ISO, 2026-12-17-H3].

**Choice of metric matters.** Fertility multiplies the number of damaged tokens, and competence determines the damage per token. Because the relative-loss disparity `R` divides by base nats (`B_L = κ_L · B_EN`), `R` partially cancels competence scaling; a regression on `R` alone conflates these effects and cannot be interpreted causally as "R -> tokenization". Conversely, `fragility / N_EN` carries an explicit φ factor.

We recommend reporting:
- extra nats for identical content;
- the matched-difficulty ratio next to R.

### 5.2 Why would a less competent model be more fragile?

`[hypothesis, not tested]` Where the model knows a language well, its predictions sit on large logit margins, so a perturbed value vector rarely changes the outcome. Where it knows the language poorly, the predictive distribution is flatter, and the same relative error in attention outputs moves more probability mass.

Two observations fit this picture, but neither proves it:
- In the highest-surprise bins, quantization noise lowers the NLL: a flatter distribution gives very unlikely targets more mass [2026-11-25-coord-MD].
- The damage concentrates in V, which feeds the residual stream directly, rather than in K [2026-11-24-H4].

A direct test would measure logit margins per language at matched base NLL. `[TODO, optional]`

### 5.3 Is it the ternary weights?

BitNet is both the only native-ternary model and the model that knows the non-English languages worst. Across FLORES-32 (`S3+s4r32`, `b < 4`), its per-token fragility (`7.49×`, or `4.49–10.92×` across 10 non-EN FLORES-11 languages) is far above EuroLLM's (`1.60×` on FLORES-32, `1.21–1.85×` on FLORES-11), and Qwen (`1.79×` on FLORES-32) does not fit a fertility-only account [2026-11-25-coord-MD, 2026-12-17-H2-fi].

On FLORES-32 (`N=32`, `ctx=1024`), the full-precision English-centric control `SmolLM2-1.7B` shows `φ_UK = 3.921×` and `κ_UK = 2.224 [2.146, 2.301]` [2026-12-17-H4]. Under our pre-registered threshold requiring `κ_UK ≥ 2.5` for an informative control, SmolLM2-1.7B formally classifies as **`uninformative_control`** (`[TODO: SmolLM2 NTREX-24 run deferred due to ~10–14 h CPU runtime past the D5 cutoff]`). Descriptively, its matched-difficulty ratio `ratio_lt4 = 3.631 [3.010, 4.520]` exceeds EuroLLM (`1.604`, `+2.027 [+1.138, +2.930]`, `P(<=0)=0.0002`) yet stays well below BitNet (`7.489`, `+3.858 [+1.999, +7.301]`, `P(<=0)=0.0000`). Whether ternary weights contribute an additional penalty beyond weak language competence therefore remains open until a full-precision model with `κ_UK ≥ 2.5` is evaluated.

### 5.4 Practical guidance

1. **Evaluate KV compression per language on parallel text.** English perplexity alone hides the gap, and on short FLORES windows English is hardly affected at all [2026-11-24-H3].
2. **Define cache policies in characters, not tokens.** It costs nothing for a model that knows the language and reallocates INT8 slots automatically. It is not enough for a model that does not know it [2026-11-24-b-H3b, 2026-11-25-coord-ISO].
3. **Spend extra bits on V, or extend the character window at low bit budgets.**
   - The disparity is carried by V [2026-11-24-H4].
   - On FLORES-32 BitNet (`4.039` effective bits, `4.058 @512`), spending INT4 bits on V (`S3V4+s4r32`) cuts `R` by 60% compared to spending the exact same bits on K (`S13+s4r32`): `+0.50` vs `+1.23 pp` (paired diff `+0.737 [+0.450, +1.015] pp`, `P(<=0)=0.0000`). However, at `≤ 3.5` effective bits, character-window `S3 C240` (`3.159` bits, `R = +0.35 pp`) beats the V-bits family on both Pareto disparity and iso-loss budget (`char_C` beats `v_bits`) [2026-12-17-H3].
4. **Calibrate clipping on mixed-language data.** One table fitted on EN+UK matches language-specific tables and transfers out of domain [2026-11-23-H1-sim, 2026-11-24-H2].
5. **Prefer single-document contexts in RAG.** Multi-document contexts degrade with position in any language, so long concatenated contexts deserve separate evaluation [2026-11-24-H1b].

### 5.5 Runtime

The C++ runtime reproduces the simulator, so the quality numbers transfer to a deployable engine [2026-11-23-H1-eng, 2026-11-23-H3].

On a 2-performance-core laptop CPU (`CPUs 0-3 = 2 P-cores × 2 HT`):
- the rotated ternary cache decodes within a few percent of INT8 (`n = 3`, indicative);
- Tenzo decodes BitNet at `24.5 tok/s` (`int8_fused`) versus `14.9 tok/s` (`14.86 tok/s`) in `bitnet.cpp` with its released `i2_s` model (`KV q8_0`, `@pp128`), while batched prefill is at parity (`~51–54` vs `~47–54 tok/s`). About `1.4×` (`1.39×`: `0.85` vs `1.18 GB` read/token) of the `1.65×` decode difference comes from storing the tied LM head in INT8 (328 MB, `+0.3%` PPL) rather than F16 (657 MB), not from kernel speedup [2026-11-26-B1, 2026-12-02-coord-B2, 2026-12-17-B2].

The memory saving of the ternary cache (3.7× vs INT8) matters for long contexts. At the lengths we evaluate, the speed is dominated by weights and the LM head.

**ARM (Raspberry Pi 4B).** Measuring a second clean platform (`4 × Cortex-A72`, NEON without dotprod, `triad 4T = 4.004 GB/s`, `throttled=0x0`) separates memory bandwidth from ISA kernel efficiency: native ARM `bitnet.cpp` saturates LPDDR4 at 2 threads (`3.34 → 3.21 tok/s` at 4T, `0.95× triad`, `memory-bound`), whereas Tenzo's untuned AVX2→NEON port remains compute-limited through 2T and reaches `3.59 tok/s` (`0.76× triad`, `mixed`, `1.119×` vs `bitnet.cpp` at `pp=16`) instead of the `1.385×` bytes ceiling, and in the matched-bytes `B2-q8` control (`token_embd -> Q8_0`, `0.8716 GB/tok`) native NEON `bitnet.cpp` remains `memory-bound` (`4.40` at 2T / `4.10 tok/s` at 4T; `4.14 tok/s` `@pp128`) and leads Tenzo (`0.849–0.877×`), isolating compute overhead in Tenzo's AVX2→NEON translation [2026-12-17-RPI4-B2Q8], while `lut` beats translated `i2s` (`4.03` vs `3.51 tok/s`) [2026-12-17-RPI4-P1, 2026-12-17-RPI4-B2]. On long-context attention (`T06`, `4T`), packed ternary KV outperforms FP32 direct by `3.2×` (`d/b = 0.31×`) by avoiding LPDDR4 saturation, and engine `ternary_rot+α / int8` disparity ratios replicate (`EN16 1.0375`, `UK32 1.1184`) despite `±1.26%` per-window rounding noise in `UK32 ternary_rot+α` (`[0.9973, 1.0061]`) [2026-12-17-RPI4-P2, 2026-12-17-RPI4-P3].

## 6. Limitations

- **Models.** Four models of 1.5–2B parameters; one native-ternary model; SmolLM2-1.7B tested on FLORES-32 only (and classified `uninformative_control` under `κ_UK ≥ 2.5`).
- **Languages.** Eleven European languages; no CJK, Arabic or Indic scripts.
- **Samples.** 24–48 windows per corpus; FLORES windows are short.
- **Metrics.** NLL only, with no downstream task: `[TODO: parallel QA or reading-comprehension check not run]`.
- **Method.** Post-training quantization only; KV-aware fine-tuning might close the gap.
- **Speed.** One CPU, one governor setting.
- **Exploratory analyses.** The decomposition, the iso-loss budget and the `excess` response were defined after seeing data and are labelled exploratory.

## 7. Tables and Figures Reference Index

### Tables (`results/paper/tables.md`, `results/paper/tables.tex`)
| Ref | Section(s) | Table Title in `results/paper/tables.md` | Key Claim IDs |
|---|---|---|---|
| Table 1 | §3.2, §4.6 | Perplexity of the KV modes, ratio to the fp32 golden reference (BitNet-b1.58-2B-4T) | `T10-01`, `T10-02`, `T10-03` |
| Table 2 | §3.2, §4.1 | Ternary-KV post-training quantization, screening on 4 windows per language (rounds r1, r2) | `T30-r1`, `T30-r2` |
| Table 3 | §3.3, §4.6 | Full-set results of the best ternary-KV schemes (16 EN + 32 UK windows), incl. calibration | `T30-r2`, `T30-r3-calib`, `2026-11-23-H1-sim` |
| Table 4 | §3.1, §4.1 | Language disparity of KV quantization: dNLL per token and the difficulty-adjusted Ukrainian effect | `T30-r3-calib`, `T30-r3-qwen` |
| Table 5 | §4.1, §4.3, §4.4, §4.6 | Parallel-corpus EN vs UK KV-quantization disparity R (pooled `Sum(dNLL)/Sum(B)` convention; incl. SmolLM2-1.7B FLORES-32 & T51 `S3V2/3/4`) | `2026-11-24-H3`, `2026-11-24-b-H4`, `2026-11-24-b-H1`, `2026-12-17-H4`, `2026-12-17-H3` |
| Table 6 | §4.1, §4.3, §4.4 | Multilingual parallel FLORES-200 disparity R vs EN across 10 non-English languages (`N=48` windows; `+ fi` & H3b) | `2026-11-24-b-H3`, `2026-11-24-b-H3b`, `2026-12-17-H2-fi` |
| Table 7 | §3.2, §4.6 | First-step logit parity of the engine (7 prompts) | `2026-11-24-L2` |
| Table 8 | §4.6, §5.5 | Clean-machine CPU speed benchmarks on Intel i3-1215U (`6/6` valid items, B1, with B2 LM-head attribution) | `2026-11-26-B1`, `2026-12-02-coord-B2`, `2026-12-17-B2` |
| Table 9 | §4.6, §5.5 | Clean-machine CPU speed benchmarks on Raspberry Pi 4B (Cortex-A72, NEON, no dotprod; B1) | `2026-12-17-RPI4-P1`, `2026-12-17-RPI4-RETEST` |
| Table 10 | §4.6, §5.5 | B2-ARM STREAM-Lite bandwidth and 1T/2T/4T decode scaling attribution on Raspberry Pi 4B | `2026-12-17-RPI4-B2`, `2026-12-17-RPI4-B2Q8` |

### Figures
| Ref | Section | Path | Claim ID(s) |
|---|---|---|---|
| Figure 1 | §4.2 | `results/2026-11-24_agent2/H4/mechanism.png` | `2026-11-24-H4` |
| Figure 2 | §4.3 | `results/2026-11-24-b_agent2/H1/char_window_coverage.png` | `2026-11-24-b-H1` |
| Figure 3 | §4.3 | `results/2026-11-24-b_agent2/H3b/multilang_char_window.png` | `2026-11-24-b-H3b` |
| Figure 4 | §4.3 | `results/2026-11-25_coordinator/iso_loss_bits/iso_loss_bits.png` (and 3-family T51 extension `results/2026-12-17_agent2/H3/iso_loss/`) | `2026-11-25-coord-ISO`, `2026-12-17-H3` |
| Figure 5 | §4.4 | `results/2026-11-25_coordinator/matched_difficulty/matched_bins.png` & `matched_ratio_vs_kappa.png` | `2026-11-25-coord-MD`, `2026-12-17-H4` |
| Figure 6 | §4.4 | `results/2026-11-25_coordinator/decomposition/decomposition.png` | `2026-11-25-coord-DEC` |
| Figure 7 | §4.4 | `results/2026-12-17_agent2/H2/fertility_vs_competence.png` | `2026-12-17-H2-fi`, `2026-12-02-coord-EXC` |
| Figure 8 | §4.5 | `results/2026-11-24_agent2/H1b/long_vs_concat_2048.png` | `2026-11-24-H1b` |
| Figure 9 | §4.6 | `results/2026-12-17_agent2/H3/pareto_bits_disparity.png` | `2026-12-17-H3` |
