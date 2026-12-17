# Discussion — draft 0 (coordinator, 2026-12-02)

_Prose draft of the Discussion section for the KV-disparity paper. Every number points to a claim id in `results/paper/claims.md` or to a coordinator note. `[TODO]` marks what depends on runs that have not happened yet (H4 SmolLM2, T51 bits Pareto, Finnish)._

## 6.1 What the disparity is

Low-bit KV caches are usually judged by one perplexity number on English. On parallel text, the same cache costs other languages more nats for the same content. This holds in three models and on two corpora, and INT8 is the only setting that is neutral (except in Qwen) [2026-11-24-H3, 2026-11-24-b-H4].

The extra loss has two sources that compound:

- **How many tokens are damaged.**
  - A high-fertility language spreads the same content over more tokens, and each of them passes through the quantized cache.
  - A recent window defined in tokens covers less of its text. For a model that knows the language, this is most of the story: in EuroLLM, a window defined in characters removes about 70% of the Ukrainian gap, and the iso-loss slot ratio on NTREX (×1.40) equals its fertility [2026-11-24-b-H3b, 2026-11-25-coord-ISO].
- **How much each token is damaged.**
  - At the same base difficulty, a token in a language the model knows poorly loses several times more. Across nine languages in BitNet this per-token fragility follows the model's cost of content κ, not fertility (β_logκ = +0.98, β_logφ ≈ 0). Czech and Spanish are split into tokens alike, yet Czech tokens lose twice as much [2026-11-26-H2; coordinator note `H2_excess`].
  - No definition of the window removes this part. Only more bits reduce it [2026-11-25-coord-ISO].

**Choice of metric matters.** The relative-loss disparity R divides by the base nats, which already grow with κ. R therefore understates the competence effect, and a regression on R alone would wrongly attribute the gap to tokenization.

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

BitNet is both the only native-ternary model and the model that knows the non-English languages worst. Its per-token fragility (×4.5–10.9) is far above EuroLLM's (×1.2–1.7), and Qwen (×1.8 on FLORES-32) does not fit a fertility-only account.

`[TODO H4]` SmolLM2-1.7B is full precision, mostly English and has a high Ukrainian cost of content. It separates the two explanations:
- a matched-difficulty ratio ≥ 3 would point to competence;
- ≤ 2 would point to the ternary weights.

## 6.4 Practical guidance

1. **Evaluate KV compression per language on parallel text.** English perplexity alone hides the gap, and on short FLORES windows English is hardly affected at all [2026-11-24-H3].
2. **Define cache policies in characters, not tokens.** It costs nothing for a model that knows the language and reallocates INT8 slots automatically. It is not enough for a model that does not know it [2026-11-24-b-H3b, 2026-11-25-coord-ISO].
3. **Spend extra bits on V.**
   - The disparity is carried by V [2026-11-24-H4].
   - `[TODO T51]` S3V4 and S13 cost exactly the same bits (4.06 per element at 512 tokens) and differ only in which of K or V gets INT4. Running both directly tests where the bits help.
4. **Calibrate clipping on mixed-language data.** One table fitted on EN+UK matches language-specific tables and transfers out of domain [2026-11-23-H1-sim, 2026-11-24-H2].
5. **Prefer single-document contexts in RAG.** Multi-document contexts degrade with position in any language, so long concatenated contexts deserve separate evaluation [2026-11-24-H1b].

## 6.5 Runtime

The C++ runtime reproduces the simulator, so the quality numbers transfer to a deployable engine [2026-11-23-H1-eng, 2026-11-23-H3].

On a 2-performance-core laptop CPU:
- the rotated ternary cache decodes within a few percent of INT8 (n = 3, indicative);
- Tenzo decodes BitNet 1.65× faster than bitnet.cpp's released model. About 1.4× of that comes from storing the LM head in INT8 rather than F16, which costs +0.3% PPL [2026-11-26-B1; coordinator note B2].

The memory saving of the ternary cache (3.7× vs INT8) matters for long contexts. At the lengths we evaluate, the speed is dominated by weights and the LM head.

## 6.6 Limitations

- **Models.** Three to four models of at most 2B parameters; one native-ternary model.
- **Languages.** Ten to eleven European languages; no CJK, Arabic or Indic scripts.
- **Samples.** 24–48 windows per corpus; FLORES windows are short.
- **Metrics.** NLL only, with no downstream task: a small parallel QA or reading-comprehension check is `[TODO]`.
- **Method.** Post-training quantization only; KV-aware fine-tuning might close the gap.
- **Speed.** One CPU, one governor setting.
- **Exploratory analyses.** The decomposition, the iso-loss budget and the `excess` response were defined after seeing data and are labelled exploratory.
