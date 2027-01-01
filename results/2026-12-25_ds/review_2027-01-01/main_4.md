# Review of *“Same Text, Higher Price: Compressing Weights and Cache across Languages”*

## Summary (in my own words)

The paper asks a simple question: at equal predictive loss (KL to the uncompressed model) on the *same* text, does a non-English language need more compression bits than English? Using parallel corpora (NTREX-128, WMT24++, and some FLORES-200), 8 languages (7 non-English, 4 Slavic), a simulated uniform asymmetric KV-cache quantizer over 19 models in 13 families (≤14B) and a matching weight quantizer over 6 models (≤4B), it reports a surcharge of about +0.64 bits per cached number above English on average. It then decomposes this into a "token-count" component (≈2/3, from the ½·log₂ token-ratio accounting) and an unexplained residual ("the rest"). It further asks whether the ordering of languages is consistent between quantized weights and cache (reporting r = 0.79 against Q4_K_M on six models), and whether models adapted to a language are relatively cheaper in their own language (a "sibling" design over several base models). An extensive audit discusses an implementation-level numerical bound of 0.27 bits that weakens many pre-registered verdicts. I understood the main idea; the paper itself, however, is presented as a compressed telegraphic skeleton rather than as a readable manuscript.

## Three strengths

1. **Unusually disciplined methodology.** Pre-registered rules, explicit separation of "description" from "established", honest reporting of failed or underpowered checks (translation probes, Qwen3-1.7B second base, Gemini/Gemma exception), and an explicit implementation-uncertainty analysis (ULP perturbation, 0.27-bit bound) are rare and valuable.
2. **Timely and useful question.** Documenting that, at equal loss and on the same text, non-English text costs more cache bits, and trying to separate the token-count part from the "beyond-token" rest, is a relevant fairness/efficiency observation for multilingual deployment.
3. **Good distinction between the cache and the weights, and between same-text and per-token effects.** The paper correctly notices that for weights the direction was already reported (Iakovenko & Dupont, 2025), and it separates "same text" from "per token" surcharges rather than conflating them.

## Weaknesses (ordered by importance)

1. **The submission is not a complete, reviewable paper.** The main text is an outline of telegraphic bullet notes, containing instructions to the authors ("name both pools", "never 'confirmed on twelve families'", "connect to Chen et al. (2026)", "wording 'we did not find', never 'first'"). Core content is missing from the main text: the definition and interpolation of the crossing metric, the derivation of the ½·log₂ token split, the model list (Appendix A cited but absent), any real model/quantizer specification, and any quantitative comparison table beyond Table 1. This is not a style issue: it makes the claims impossible to check and the paper impossible to evaluate as a finished contribution. As submitted, it cannot be accepted.
2. **By the paper's own criteria, most headline claims are fragile.** The 0.27-bit implementation bound swallows many margins: Polish, Czech, Turkish are "met" but with lower limits 0.03–0.08, hence "not established"; the crossing for the abstract's +0.64 has a lower limit 0.07 below the bound; Qwen3-8B flips sign depending on reference level (+0.19, −0.05, +0.19, +0.11 at 8/11/23/32 levels); the bound was measured on the cache and carried over to weights without validation. What remains established is thin and mostly descriptive.
3. **Practical relevance is not established.** No task-level result has power: translation probes fail on all four pairs, number search is one model with a CI of [−6.9, 5.4] points, and the paper itself says a difference between languages on a task is "not established". So the paper shows a *metric-level* cost, not a *deployment*-level cost.
4. **The metric is quantizer-specific and the split is an accounting convention, not a mechanism.** "+0.64 bit per cached number" comes from the authors' own simulated grid at 16 levels (4 bits + scale/min) on NTREX. Different quantizers give different (even opposite) signs (Chen et al., 2026). The "token part = ½·log₂(token ratio)" formula is asserted, not derived, and "the rest" is a residual with no explained cause; yet Section 6 draws strong shares from it ("61–65% of the 9B difference is the other languages getting dearer"). The word "probably" in Section 4 is doing too much work.
5. **Limited external validity.** 8 languages, 7 non-English, mostly European; "English is the only original", and the check with English as the translation covers only six models ≤4B and excludes Bulgarian and Greek. NTREX is 32 windows. Cache evidence is mostly a simulator, and the real llama.cpp q4_0 check is explicitly *not* independent (the simulator contains the rotated q4_0). Adaptation evidence is small (one 1B base, 100M tokens, two seeds; second base stopped at the probe) and confounded ("German not separated from Ukrainian"; most of the effect is other languages getting dearer). The r = 0.79 headline rests on 5 of 6 models, TinyLlama at 0.25, margins 0.47–0.50 near the 0.5 threshold, no confirmation on six other families, and r falls to 0.62 with CI [0.07, 0.96] when German and Ukrainian are removed.
6. **Statistical practice.** Bootstrap over 6–13 families yields the very wide intervals seen throughout; there is no correction for the large number of tests, and the model pool mutates ("19 models", "25 models", "Qwen3-8B joins the pool after 26.12"). Equal weighting by family with many singleton families further inflates uncertainty.
7. **No quantitative comparison to prior work.** Related work is a list of one-line verdicts ("the weights column repeats the direction", "English hardest"), not a quantitative comparison; the paper never states how its +0.64 compares to prior measured magnitudes.

## Claims the evidence does not support

- "+0.64 bit per cached number on average" as a language property: it is a property of one simulated quantizer, one reference level (16 levels), one corpus (NTREX), and one definition of the crossing; other quantizers can reverse the sign.
- "The order of languages is consistent between weights and cache": supported only for six models ≤4B on one corpus, driven by five of six models, not established on six other families, and sensitive to the language set.
- "Adapted models are relatively cheaper in the language of training": the dominant effect is other languages getting dearer; several pairs are confounded; the "only the language changes" experiment is a 1B/100M-token toy, with the second base failing its pre-registered probe. "Relatively cheaper" is supported; "because of adaptation" is not.
- "No difference between languages on a task": a CI of [−6.9, 5.4] on one model is absence of evidence, not evidence of absence.
- "The token share is 0.65–0.73": this rests on an un-derived accounting convention and shifts to 0.48–0.60 when English is the translation — unexplained.
- Any weight-side claim near the bound: the bound was measured on the cache, and the paper admits weights were not perturbed for the 4B and Q4_K_M cells.
- The implicit abstract framing that the paper "shows the same text costs more under compression": for weights this was already shown by prior work, as the paper itself notes; the new content is narrower than the title suggests.

## What is unclear

- The exact metric: how the "bits at which a language loses as much as English" crossing is computed (interpolation, monotonicity, presence of a crossing), and why "16 levels" (= 4 bits) is the reference level.
- The derivation of the ½·log₂ token-ratio split and why it is measured in "bits per cached number".
- What exactly "the rest" contains, and why it is attributed to language rather than to tokenizer segmentation, translationese, context length, or model-family idiosyncrasy.
- The model pool: which 19/25 models, which weights (base vs chat), context length and window size, how KL is summed over positions.
- The relationship between "bits per number" and actual storage bits (4-bit grid + scale + minimum = 5 bits; Q4_K_M 4.8–5.3 bits); the headline number's unit is ambiguous.
- The logic of the 0.27-bit bound ("twice the largest shift") and of the 0.5 and 0.10 thresholds; which claims are exempt and why.
- What "in our implementation" changes in practice; what the direct 4B check does and does not rescue (the authors partly answer this in Appendix F, but the main text cannot be followed without the missing appendix tables).
- The status of several statements ("met" followed immediately by "not established"); phrasing such as "26.12" and "Qwen3-8B (the base of the CoT-SFT pair), new" is impenetrable without context.

## What to cut

- All meta-instructions and self-admonitions ("never 'first'", "name the measure", "connect to Chen et al.") — these are author notes, not scientific content. State each claim once, with its status.
- The long robustness catalogue that all ends in "not established" (Q8_0/Q6_K weak, without-rotation, second German model, Qwen3-1.7B probe, 11-pair output-sensitivity audit): compress into one table in an appendix and one sentence in Limitations.
- The translation probes and the single-model number-search task in their current form: they add no conclusion; either cut them or replace with one adequately powered task.
- The repeated restatement of the same caveat in Abstract, Section 6, Limitations, and Appendices F/G. The 0.27-bit bound should be explained once and then applied via a status column, not re-argued in every bullet.
- The paragraph-per-cited-work Related Work list; replace with grouped paragraphs plus a small comparison table (metric, corpus, languages, models, direction).

## Missing related work

Not checked (I did not verify external bibliography outside the provided file). Within the paper's own reference list, I noted no citation of standard weight-only post-training quantization methods (e.g., GPTQ, AWQ) and no KV-cache compression methods beyond KIVI/QuaRot (e.g., eviction methods H2O, SnapKV) — but I have not verified these as required citations in this review; treat as "not checked".

## Does the paper answer "so what in practice?"

**Only partially, and weakly.** In practice it offers a diagnostic: non-English text effectively costs more cache bits at equal loss, and a language-adapted model may offset part of that cost. But the bridge to decisions is missing: no established task-level or translation-level consequence, no deployment recommendation (which quantizer, which languages to budget extra bits for), and a metric whose magnitude is tied to the authors' quantizer and reference level. The paper is a measurement/fairness diagnostic for researchers, not an actionable practitioner result, and it currently says so itself.

## Scores (1–5)

| Criterion | Score |
|---|---|
| Soundness | 3 (careful and honest, but many claims fail its own criteria and the manuscript is incomplete) |
| Excitement | 2 |
| Overall | 2 |
| Confidence | 3 |

## Decision

**Reject** (as submitted). The underlying work is careful and the question worthwhile, but the submission is an unfinished, telegraphic skeleton and, even read charitably, the claims that survive its own 0.27-bit bound and narrow model/language coverage are mostly descriptive with no established practical consequence.

## Three edits that would raise the score the most

1. **Turn the skeleton into a paper.** Add the missing method in the main text (metric definition, derivation of the token/rest split, exact quantizers, model table), strip all meta-instructions, state each claim once with an explicit status, and provide the one quantitative comparison table against prior work. Without this the paper cannot be fairly assessed.
2. **Establish at least two headline claims at the precision the paper itself demands.** Either reduce numerical noise (fix the implementation, or use paired within-window/within-model contrasts that cancel the ULP shift) or increase families/windows until the pre-registered lower limits sit above the bound for the central claims (at minimum the +0.64 surcharge and the weight–cache ordering); demote everything else to a clearly labelled exploratory appendix.
3. **Add one adequately powered downstream consequence and broaden coverage.** A translation or task evaluation with enough pairs/models to move chrF++ (or an accuracy task) under compression, plus more language families and real engine caches above 4B, would convert the diagnostic into a practical result.
