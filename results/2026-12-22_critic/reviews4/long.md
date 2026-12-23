# Submission L (long paper, 8 pages). Workshop on Slavic NLP. Abstract, claims and tables; no full text exists yet

**Working title.** Same Text, Higher Price: Compressing Weights and Cache across Languages

**Abstract.** Quantization saves memory, but its cost is usually measured on English. We compare the loss that quantization causes on the same parallel text in English and in seven other languages (Ukrainian, Polish, Czech, Bulgarian, German, Turkish, Greek). With a simulated uniform quantizer on the key-value cache of 19 models from 13 families, up to 14 billion parameters, the other languages need 0.64 more bits per cached number on average to lose as little as English; about three quarters of this follows from the larger number of tokens. In six models of 1 to 4 billion parameters we also compress the weights, both on the same uniform grid and with the Q4_K_M format of llama.cpp. Within five of the six models the languages that are expensive for the cache are also expensive for the weights; the match is weak for the milder formats Q8_0 and Q6_K. In two bases, a model further trained on Ukrainian and one further trained on Bulgarian differ as expected: each language is cheaper in the model trained on it than in its sibling. On a retrieval task a 4-bit cache costs about 11 points in every language; storing only the keys of the first layer in 8 bits returns 7.7 of them in Qwen3-4B.

**Measure.** KL divergence between the uncompressed and the compressed model, summed over 32 parallel windows of NTREX. "Extra bits": bits per cached number at which a language loses as much as English does at 16 levels, minus 4. Most rules and thresholds were fixed before the data; the pool of 19 models was put together afterwards.

**Table 1. Extra bits for the cache, 19 models, 13 families** (mean over families, 95 % interval over families)

| | same text, total | from more tokens | remainder |
|---|---|---|---|
| mean of seven languages | +0.64 [0.53, 0.75] | +0.47 | +0.17 [0.09, 0.27] |
| DE | +0.36 | +0.26 | +0.10 [0.04, 0.16] |
| CS | +0.62 | +0.36 | +0.26 [0.16, 0.37] |
| PL | +0.70 | +0.46 | +0.24 [0.15, 0.35] |
| BG | +0.70 | +0.52 | +0.17 [0.06, 0.30] |
| UK | +0.64 | +0.51 | +0.13 [0.02, 0.25]; t interval [-0.00, 0.27] |
| TR | +0.66 | +0.37 | +0.29 [0.19, 0.39] |
| EL | +0.82 | +0.80 | +0.02 [-0.12, 0.17] |

The mean stays above zero without any one language and without any one family. For equal loss *per token* the mean is +0.21 [0.12, 0.30]; in 5 of 13 families it is below 0.1. The rule fixed in advance for Ukrainian per token (12 models, 7 families) ended "undetermined": +0.14 [-0.01, 0.30]; Polish, Czech and Turkish were confirmed. One larger model, Gemma-3-27B, shows no surcharge for the same text: +0.03 [-0.16, 0.26]. The effect is not specific to Slavic languages (Slavic minus Turkish +0.01).

**Table 2. KL for the same text relative to English (= 1), geometric mean of seven languages, and correlation r of the order of the languages (per token) with the cache**

| Model | tokens alone | cache, 16 levels | weights, 16 levels | weights, Q4_K_M | r, Q4_K_M with cache |
|---|---|---|---|---|---|
| Falcon3-3B | 2.99 | 3.05 | 3.24 | 3.52 | 0.98 |
| Gemma-2-2B-IT | 1.65 | 2.38 | 2.57 | 2.85 | 0.88 |
| Granite-3.3-2B | 2.13 | 4.29 | 3.66 | 3.30 | 0.88 |
| Phi-4-mini | 1.71 | 3.64 | 2.70 | 1.95 | 0.82 |
| Salamandra-2B | 1.36 | 1.54 | 1.75 | 1.90 | 0.94 |
| TinyLlama-1.1B | 2.00 | 3.23 | 4.38 | 3.78 | 0.25 |
| all six | 1.91 [1.59, 2.34] | 2.88 [2.16, 3.66] | 2.93 [2.30, 3.66] | 2.78 [2.24, 3.41] | **0.79 [0.55, 0.93]** |

The rule for r (fixed in advance: lower bound above 0.5, Q4_K_M) is met. On different windows for weights and cache r = 0.77. Without any single model other than TinyLlama the lower bound falls to 0.47-0.50. Other formats: Q8_0 0.43 [0.16, 0.71], Q6_K 0.49 [0.29, 0.71], Q5_K_M 0.70, Q3_K_M 0.85, Q2_K 0.71. Uniform grid on the weights: 0.86 [0.64, 0.97]. Equal noise on the last hidden state, which knows nothing about weights or cache, gives 0.40 with the cache; Q4_K_M minus this: +0.39 [0.17, 0.62]. The engine also rounds activations to 8 bits, so a format is "weights as the engine runs them".

**Table 3. Siblings: a model trained further on Ukrainian (MamayLM) and one on Bulgarian (BgGPT) from the same base; cache only.** How many bits cheaper a language is in the model trained on it than in the sibling

| Base | NTREX | WMT24++ |
|---|---|---|
| Gemma-3-4B | 0.25 [0.21, 0.29] | 0.24 [0.20, 0.28] |
| Gemma-2-9B | 0.50 [0.44, 0.55] | 0.49 [0.43, 0.54] |

At 9B, 61-65 % of this difference is other languages getting more expensive, not the taught language getting cheaper. Against the pretrained 4B base the taught language also became more expensive (less than the others). In another model (Qra-1B, Polish) no drop was found.

**Sibling and pair details.** Over seven base/adapted pairs (three Gemma bases, Llama-3.1-8B, TinyLlama) the taught language falls by 0.41 bits [0.22, 0.59] more than the control languages (NTREX); WMT24++, six pairs: 0.34 [0.20, 0.50]. Once the sensitivity of the output to noise is removed, this rule is undetermined on both corpora. For quantized weights the siblings have not been measured.

**Table 4. Needle task, Qwen3-4B, 8192 tokens, 100 contexts, four languages (English, Polish, Ukrainian, Czech), real engine.** Mean of single-number and four-number questions

| Cache | bits per number | accuracy, % | against 16-bit |
|---|---|---|---|
| f16 | 16 | 80.4 | |
| q5_0, uniform | 5.50 | 81.0 | +0.6 [-0.8, 1.9] |
| per-layer plan chosen on English | 5.50 | 79.9 | -0.5 [-2.0, 1.1] |
| q4_0, keys of layer 0 in 8 bits | 4.56 | 77.5 | -2.9 [-4.9, -1.0] |
| q4_0, keys of layer 18 in 8 bits (control) | 4.56 | 70.8 | -9.6 [-12.3, -6.8] |
| q4_0, uniform | 4.50 | 69.8 | -10.7 [-13.4, -7.9] |

First-layer recipe minus q4_0: +7.7 points [5.0, 10.4] (rule met). Plan minus q5_0 at the same memory: -1.1 [-2.9, 0.7] (rule: gain below 2 points). No difference between languages is seen: Slavic minus English in the damage of q4_0 -0.7 [-6.9, 5.4]; in the gain of the recipe +3.3 [-2.8, 9.5]. The recipe is shown for Qwen3 only; in EuroLLM-1.7B it changes nothing.

**Table 5. Per-layer bit plans for the cache (KL).**

| Quantity | Value |
|---|---|
| English plan against own-language plan, equal calibration size, ln KL, six models | +0.085 [0.071, 0.100] |
| plan from a mixture without the target language against English plan, five models | -0.085 [-0.117, -0.052] |
| plan against q5_0 in the real engine, Ukrainian, ln KL | Qwen3-0.6B -2.19, 1.7B -1.65, 4B -0.71; EuroLLM-1.7B +0.06 [-0.02, 0.15] |

Two of six conditions set in advance for the plans were not met.

**Larger models.** Six models of 10-14 billion: +0.66 [0.26, 1.06] for the same text, 0 of 42 cells below zero. Gemma-3-27B is the exception named above.

**Limits.** Weights only up to 4 billion parameters and on one corpus; the reasons are not known; siblings only from Gemma bases.

**Closest work.** "Equal Tokens, Unequal Losses" (anonymous, 2026) studies *evicting* cache tokens in eight languages and explains the gap by the share of tokens kept. Marchisio et al. 2024 and others measure accuracy after weight quantization by language.
