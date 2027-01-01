## Summary

The paper asks whether adapting a base model to one language changes how much post-training compression damages that language relative to other languages, and who bears the damage. It compares “siblings” — models derived from the same base but adapted to different languages — on parallel NTREX-128 and WMT24++ text. The main outcome is a KL-based “surcharge”: extra bits per compressed parameter needed for a language to reach English-level loss at a reference setting. The authors use simulated cache and weight quantizers, llama.cpp Q4_K_M, and one controlled same-recipe training run at 1B. They find that in most published sibling pairs the taught language has a lower surcharge than in the sibling, while untaught languages can become more expensive; a controlled 1B training reproduces the cache/weight asymmetry, but a second base fails the pre-set probe threshold and a CoT-SFT pair reverses the against-base result. Section 5 decomposes the unadapted-model English surcharge into a token-count part and a residual; Section 6 examines agreement between language orderings under weights and cache. The work is best described as a careful measurement/caution paper, not a task-performance paper.

## Strengths

1. **Strong epistemic discipline.** The paper pre-specifies rules, reports failed rules and negative results, includes placebo contrasts, distinguishes confirmatory results from “description” analyses, and repeatedly refuses to overclaim (“we did not find”, not “first”). It also states that intervals describe texts, not adaptations. This is unusually honest and is the paper’s best feature.
2. **A genuinely interesting and understudied question with a sensible comparative design.** Language-specific adaptation and compression are usually studied separately; comparing sibling adaptations on the same text, and asking both “does the taught language suffer less?” and “do the others pay?”, is a useful framing. The inclusion of Slavic languages and several model families is appropriate for this venue.
3. **Substantial measurement and robustness work.** The paper separates tokenization from residual loss, uses two corpora, checks translation direction and original-vs-translated text, tests quantizer rotations and ULP perturbations, and validates part of the simulator against llama.cpp. The authors are careful about what “same text”, “bits”, and “surcharge” can mean.

## Weaknesses (ordered by importance)

1. **The central causal claim is not cleanly identified.** Most evidence comes from published sibling pairs that differ in data, recipe, producer, architecture, and training budget. The only controlled “only the language changes” experiment is one 1B base with 100M tokens and two seeds, and the second base fails the pre-registered probe threshold. The paper acknowledges this, but the title, abstract, and headline results still read as a general property of adaptation. “Four of five pairs on four bases” is a convenience sample, not a population estimate, and no uncertainty is reported over adaptations or model families.
2. **The outcome is KL, not user-visible quality, and the practical link is absent.** The paper itself notes that KL is a loss of distribution, not of answer quality, and that near the uncompressed model KL predicts benchmark scores poorly — precisely the regime where Q4_K_M falls. Translation probes had no power, the number-search probe found no language difference, and accuracy of siblings was not measured. Thus “what compression costs” is not established in any task-relevant sense.
3. **Construction makes the main contribution difficult to verify.** Even setting aside prose style, the manuscript lacks a recoverable argument: “surcharge”, “effect”, “crossing of curves”, and the half-difference formula are scattered and never defined clearly in one place; the abstract is a bullet log rather than a statement of question, result, and limit; and the main text is dominated by meta-commentary about rules and wording. Two citations still say “reference to add”, and the relationship between confirmatory and exploratory analyses is hard to reconstruct. This is a construction failure, not merely a stylistic preference.
4. **Sensitivity of the main measure is not adequately resolved.** The absolute surcharge depends on the English reference level — the paper reports one Qwen3-8B base changing from +0.19 to −0.05 to +0.19 to +0.11 as the reference moves from 8 to 11 to 23 to 32 levels — but the sibling effect is not systematically checked across reference levels. Q4_K_M also quantizes the output head, which the authors note can silence non-Latin tokens; that is a potential confound between the simulated grid and the “real format” result. The ULP bound is carried from a different measure to the crossing with limited justification.
5. **Many analyses are exploratory and the multiplicity is unclear.** There are many rules, many outcomes, many “description” checks, and post-hoc threshold changes. Pre-registration helps, but the paper does not explain how many hypotheses were tested, how “met/not met” verdicts should be aggregated, or how the reported intervals account for model/pair selection. The placebo is a maximum over untaught contrasts, not a formal null, and in the closest case it is driven by one Turkish window.
6. **Section 6 adds little.** The language-order correlation is moderate (r = 0.79 for Q4_K_M, 0.86 for the grid), the lower limit is 0.47–0.50 without one model, TinyLlama is an unexplained outlier (r = 0.25), six other families are not established, and the ordering depends on the language set. The result is interesting as a sanity check but does not yet carry a general claim.

## Claims the evidence does not support

- **A general “the taught language gets cheaper under compression” claim.** The data support this for a small, confounded set of published pairs plus one controlled 1B run; they do not support it as a general adaptation effect. The Qwen3-8B CoT-SFT result, the failed second-base probe, the 4B instruction-tuned-base reversal, and the Llama-2 non-result are boundary conditions, not mere footnotes.
- **“One range is enough: 0.25 to 1.01 bits (cache), 0.21 to 0.84 (weights).”** This is a sample min–max from four or five pairs, not an estimated range. It has no uncertainty, depends on the reference level and quantizer, and is contradicted in spirit by the paper’s own statement that the size varies and there is no typical value.
- **“Most of the +0.64-bit surcharge comes from the number of tokens.”** This is an accounting identity under the authors’ definition, not an explanatory finding. The token share (0.73) is constructed, the “rest” is +0.17 and below the implementation bound, and token ratio belongs to the tokenizer, not to the language. The paper says “accounting, not a cause” in the body, but the abstract’s wording reads as a causal decomposition.
- **The general “who pays” claim.** The statement that the larger part is the language becoming dearer in the sibling is true for the published 7B/9B pairs under their measure, but fails at 4B, fails for the authors’ own training under weights (own fall 0.69 of the effect), and is not established for Llama-2. It should be stated as a property of specific pairs, not of adaptation.
- **A general ordering of languages across weights and cache.** Supported only for six small models, with a thin margin and an unexplained TinyLlama exception; not supported for the six additional families tested.
- **“The effect is there in a real format” as a strong claim.** It is shown in three Q4_K_M pairs, with a different metric from the main crossing measure, no Llama-2, and a possible output-head confound. The authors qualify this, but the abstract’s “one clause” format makes it sound more settled than it is.

## What is unclear

- Exact definitions and formulas for “surcharge”, “effect”, “crossing of curves”, the role of the 16-level/4-bit English reference, and why the effect is “half the difference of the two bold cells”.
- Which base is used at 4B and 9B in Table 1: pretrained or instruction-tuned. The figure and text mention two bases, with opposite signs against base, but Table 1 has a single row per base family.
- How the pre-registration was documented (public? dated?), how many hypotheses/rules were tested, and how multiple comparisons are handled.
- How the simulated quantizers map to llama.cpp Q4_K_M, including the treatment of embeddings, output head, activations, and bit accounting; and whether the head effect could drive the Q4_K_M results.
- What “confidence of the model” correction means; the formula in Appendix F is not readable as printed.
- How the “pool of 19” relates to the “25 models”, the six weight models, and the 13 families; how family means and “interval of the sum over families” are computed.
- What exactly “same text” means when tokenizations differ, and how loss per token is aggregated across models with different token counts.
- What the second-base probe actually tested (only Ukrainian?), and why a result of +0.073 with CI excluding zero is treated only as “below threshold” rather than as a positive but weak effect.
- What practical decision, if any, follows from the tokenization decomposition; the paper checks that English-original text behaves similarly but does not test a tokenizer intervention.

## What to cut

- The mass of pre-registration/rule-status meta-commentary from the main text (“rule written before the data”, “never ‘first’”, “say cache and weights apart”, “in the same paragraph”, “not established”). Move it to a compact appendix table.
- The bullet-fragment abstract; replace it with a normal abstract that states question, design, main result, and limits.
- Most of Section 6, or reduce it to one short paragraph and an appendix table. It is exploratory and does not carry the paper.
- Detailed ULP-bound, rotation, no-break-space, and English-translation checks from the main narrative; keep a one-paragraph summary and put the rest in appendices.
- The negative probes (number search, translation, second base, 25-model pool, Gemma-3-27B) can be condensed into a single limitations table; their message matters, but their current detail overwhelms the main result.
- All “reference to add” placeholders and unfinished citations.

## Missing related work

Not checked. I read only the manuscript and did not verify external literature. Within the paper’s own citations, multilingual quantization robustness, language-specific adaptation, tokenizer fairness, and KV-cache compression are represented, but I cannot certify completeness.

## Does the paper answer “so what in practice?”

Only partly, and defensively. The practical takeaway is real but modest: do not evaluate a compressed adapted model only in the language it was adapted to or only in English; check both the taught language and the untaught languages, because the damage can be asymmetric. The tokenization decomposition also usefully suggests that tokenizer choice is a major lever for multilingual cost. But the paper gives no typical effect size, no task-level consequence, and no decision rule. It explicitly says the size varies between pairs and that translation effects are not established. A practitioner is left with “evaluate more broadly”, which is sound advice but not an actionable recommendation about which quantization scheme to use or when the asymmetry changes a real decision.

## Scores

- Soundness: **3/5**
- Excitement: **3/5**
- Overall: **2/5**
- Confidence: **4/5**

## Decision

**Reject.** There is a potentially publishable measurement/caution paper here, and the authors’ transparency is commendable, but the current manuscript is not yet a coherent paper and its central practical claim is not supported by task-level evidence. A major rewrite plus either stronger causal identification or an explicit reframing as a descriptive measurement study would be needed before resubmission.

## Three edits that would raise the score the most

1. **Rewrite the paper as a normal research paper with definitions and a Results section.** Define “surcharge”, “effect”, the crossing procedure, and the token/residual decomposition in one place with equations and a worked example; replace the bullet abstract; move rule-tracking, ULP bounds, and checklists to a compact appendix table; fix all unfinished references. Make the main result reconstructable without the appendices.
2. **Separate causal from descriptive evidence and quantify uncertainty over pairs.** Present the published-sibling analyses as case studies, foreground the controlled 1B experiment as the only causal evidence, and add an analysis over pairs/base families (hierarchical bootstrap or random-effects summary) rather than a min–max “range.” Check the sibling effect across English reference levels and quantizer variants, and state clearly which conclusions survive which confound.
3. **Connect the KL asymmetry to a decision or stop calling it “cost.”** Either add an adequately powered quality/task experiment or a calibration study showing at what KL difference benchmark accuracy changes, or include a decision-oriented analysis (e.g. for a fixed bit budget, does language-aware bit allocation beat uniform quantization?). If neither is feasible, reframe explicitly as a KL measurement study and say that no practical quantization policy follows beyond broader evaluation.
