# Discussion — draft 0 (coordinator, 2026-12-02)

_Prose draft of the Discussion section for the KV-disparity paper. Every number points to a claim id in `results/paper/claims.md` or to a coordinator note. Updated 2026-12-17 with `2026-12-17-H2-fi`, `2026-12-17-H3`, `2026-12-17-H4`, and `2026-12-17-B2`; remaining `[TODO]` markers indicate unrun checks (`SmolLM2 NTREX-24`, downstream task check, optional logit-margin probe)._

## 6.1 What the disparity is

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

## 6.2 Why would a less competent model be more fragile?

`[hypothesis, not tested]` Where the model knows a language well, its predictions sit on large logit margins, so a perturbed value vector rarely changes the outcome. Where it knows the language poorly, the predictive distribution is flatter, and the same relative error in attention outputs moves more probability mass.

Two observations fit this picture, but neither proves it:
- In the highest-surprise bins, quantization noise lowers the NLL: a flatter distribution gives very unlikely targets more mass [2026-11-25-coord-MD].
- The damage concentrates in V, which feeds the residual stream directly, rather than in K [2026-11-24-H4].

A direct test would measure logit margins per language at matched base NLL. `[TODO, optional]`

## 6.3 Is it the ternary weights?

BitNet is both the only native-ternary model and the model that knows the non-English languages worst. Across FLORES-32 (`S3+s4r32`, `b < 4`), its per-token fragility (`7.49×`, or `4.49–10.92×` across 10 non-EN FLORES-11 languages) is far above EuroLLM's (`1.60×` on FLORES-32, `1.21–1.85×` on FLORES-11), and Qwen (`1.79×` on FLORES-32) does not fit a fertility-only account [2026-11-25-coord-MD, 2026-12-17-H2-fi].

On FLORES-32 (`N=32`, `ctx=1024`), the full-precision English-centric control `SmolLM2-1.7B` shows `φ_UK = 3.921×` and `κ_UK = 2.224 [2.146, 2.301]` [2026-12-17-H4]. Under our pre-registered threshold requiring `κ_UK ≥ 2.5` for an informative control, SmolLM2-1.7B formally classifies as **`uninformative_control`** (`[TODO: SmolLM2 NTREX-24 run deferred due to ~10–14 h CPU runtime past the D5 cutoff]`). Descriptively, its matched-difficulty ratio `ratio_lt4 = 3.631 [3.010, 4.520]` exceeds EuroLLM (`1.604`, `+2.027 [+1.138, +2.930]`, `P(<=0)=0.0002`) yet stays well below BitNet (`7.489`, `+3.858 [+1.999, +7.301]`, `P(<=0)=0.0000`). Whether ternary weights contribute an additional penalty beyond weak language competence therefore remains open until a full-precision model with `κ_UK ≥ 2.5` is evaluated.

## 6.4 Practical guidance

1. **Evaluate KV compression per language on parallel text.** English perplexity alone hides the gap, and on short FLORES windows English is hardly affected at all [2026-11-24-H3].
2. **Define cache policies in characters, not tokens.** It costs nothing for a model that knows the language and reallocates INT8 slots automatically. It is not enough for a model that does not know it [2026-11-24-b-H3b, 2026-11-25-coord-ISO].
3. **Spend extra bits on V, or extend the character window at low bit budgets.**
   - The disparity is carried by V [2026-11-24-H4].
   - On FLORES-32 BitNet (`4.039` effective bits, `4.058 @512`), spending INT4 bits on V (`S3V4+s4r32`) cuts `R` by 60% compared to spending the exact same bits on K (`S13+s4r32`): `+0.50` vs `+1.23 pp` (paired diff `+0.737 [+0.450, +1.015] pp`, `P(<=0)=0.0000`). However, at `≤ 3.5` effective bits, character-window `S3 C240` (`3.159` bits, `R = +0.35 pp`) beats the V-bits family on both Pareto disparity and iso-loss budget (`char_C` beats `v_bits`) [2026-12-17-H3].
4. **Calibrate clipping on mixed-language data.** One table fitted on EN+UK matches language-specific tables and transfers out of domain [2026-11-23-H1-sim, 2026-11-24-H2].
5. **Prefer single-document contexts in RAG.** Multi-document contexts degrade with position in any language, so long concatenated contexts deserve separate evaluation [2026-11-24-H1b].

## 6.5 Runtime

The C++ runtime reproduces the simulator, so the quality numbers transfer to a deployable engine [2026-11-23-H1-eng, 2026-11-23-H3].

On a 2-performance-core laptop CPU (`CPUs 0-3 = 2 P-cores × 2 HT`):
- the rotated ternary cache decodes within a few percent of INT8 (`n = 3`, indicative);
- Tenzo decodes BitNet at `24.5 tok/s` (`int8_fused`) versus `14.9 tok/s` (`14.86 tok/s`) in `bitnet.cpp` with its released `i2_s` model (`KV q8_0`, `@pp128`), while batched prefill is at parity (`~51–54` vs `~47–54 tok/s`). About `1.4×` (`1.39×`: `0.85` vs `1.18 GB` read/token) of the `1.65×` decode difference comes from storing the tied LM head in INT8 (328 MB, `+0.3%` PPL) rather than F16 (657 MB), not from kernel speedup [2026-11-26-B1, 2026-12-02-coord-B2, 2026-12-17-B2].

The memory saving of the ternary cache (3.7× vs INT8) matters for long contexts. At the lengths we evaluate, the speed is dominated by weights and the LM head.

## 6.6 Limitations

- **Models.** Four models of 1.5–2B parameters; one native-ternary model; SmolLM2-1.7B tested on FLORES-32 only (and classified `uninformative_control` under `κ_UK ≥ 2.5`).
- **Languages.** Eleven European languages; no CJK, Arabic or Indic scripts.
- **Samples.** 24–48 windows per corpus; FLORES windows are short.
- **Metrics.** NLL only, with no downstream task: `[TODO: parallel QA or reading-comprehension check not run]`.
- **Method.** Post-training quantization only; KV-aware fine-tuning might close the gap.
- **Speed.** One CPU, one governor setting.
- **Exploratory analyses.** The decomposition, the iso-loss budget and the `excess` response were defined after seeing data and are labelled exploratory.
