# Submission A (short paper, 4 pages). Workshop on Slavic NLP. Plan with claims and tables; no full text exists yet

**Working title.** Same Text, Higher Price: Compressing Weights and Cache across Languages

**Claims**
1. For the same text the seven other languages need 0.64 [0.53, 0.75] more bits per cached number than English on average (19 models up to 14B, 13 families). A share of 0.65-0.73 of this follows from the larger number of tokens; the rest is relative to English and uneven.
2. In five of six models up to 4B the order of languages, per token, is similar for the cache and for the weights at about 4 bits (uniform grid and Q4_K_M).
3. A language a model was further trained on is relatively cheaper than in a sibling trained on another language.

**Measure.** KL divergence between the uncompressed and the compressed model on 32 parallel windows of NTREX (eight languages: English, German, Czech, Polish, Bulgarian, Ukrainian, Turkish, Greek); WMT24++ as a second corpus where stated. Unit: bits per cached number at which a language loses as much as English does at 16 levels (4 bits), minus 4 ("surcharge"). Cache: simulated uniform grid after a rotation. Weights: the same grid, or the Q4_K_M format of llama.cpp. The first sibling pair (Gemma-3-4B, cache, both corpora) was found after the data; the rule for repeating it was written because of it and before the data of every other sibling row. Rules for the pairs and for the order of languages were also written before their data; the pool of 19 models and all items marked "description" came after. Intervals are 95 %.

**Plan.** Introduction 0.5 page; related work 0.4; measure and data 0.6; claim 1 with one figure 0.9; claim 2 with Table 1 0.8; claim 3 0.45; conclusion 0.35. Limitations outside the limit.

**Claim 1, details.** By language: German +0.36, Czech +0.62, Polish +0.70, Bulgarian +0.70, Ukrainian +0.64, Turkish +0.66, Greek +0.82. The rest beyond tokens: +0.17 [0.09, 0.27] on average, near zero for Greek, below zero in 33 of 133 cells; against German as the reference +0.07 [-0.01, 0.18]. Per token the rule written in advance for Ukrainian (12 models) ended "undetermined", +0.14 [-0.01, 0.30]; Polish, Czech and Turkish were confirmed. The sign per token is reversed in Qwen3-14B and Gemma-3-12B. Outside the pool, Gemma-3-27B: +0.03 [-0.16, 0.26], or +0.18 [0.07, 0.28] without one English window; all 24 models (the 19, this one and four more of 10-14B: OLMo-2-13B, Falcon3-10B, Mistral-Nemo, Phi-4; description): +0.65 [0.52, 0.77]. Not specific to Slavic languages (Slavic minus Turkish +0.01).

**Table 1. KL for the same text relative to English (= 1), geometric mean of seven languages, and the correlation r of the order of the languages (per token) with the cache**

| Model | tokens alone | cache, 16 levels | weights, 16 levels | weights, Q4_K_M | r, Q4_K_M with cache |
|---|---|---|---|---|---|
| Falcon3-3B | 2.99 | 3.05 | 3.24 | 3.52 | 0.98 |
| Gemma-2-2B-IT | 1.65 | 2.38 | 2.57 | 2.85 | 0.88 |
| Granite-3.3-2B | 2.13 | 4.29 | 3.66 | 3.30 | 0.88 |
| Phi-4-mini | 1.71 | 3.64 | 2.70 | 1.95 | 0.82 |
| Salamandra-2B | 1.36 | 1.54 | 1.75 | 1.90 | 0.94 |
| TinyLlama-1.1B | 2.00 | 3.23 | 4.38 | 3.78 | 0.25 |
| all six | 1.91 [1.59, 2.34] | 2.88 [2.16, 3.66] | 2.93 [2.30, 3.66] | 2.78 [2.24, 3.41] | 0.79 [0.54, 0.93] |

The rule for r (lower limit above 0.5, Q4_K_M) is met with a thin margin: without any one of the five models other than TinyLlama the lower limit is 0.47-0.50. Without German and Ukrainian (the worst of 21 pairs of languages, description) r falls to 0.57 [0.02, 0.93], and to 0.62 [0.08, 0.95] for the uniform grid, mostly through TinyLlama; the other five models keep 0.84 and 0.90. Q8_0 0.43 [0.16, 0.71] and Q6_K 0.49 [0.29, 0.71] are weak. Uniform grid on the weights: 0.86 [0.64, 0.97].

**Claim 3, details (one paragraph in the paper).** How many bits cheaper a taught language is than in the sibling, mean of the two languages:

| Base | Taught languages of the two siblings | Cache, NTREX | Cache, WMT24++ | Weights, NTREX |
|---|---|---|---|---|
| Gemma-3-4B | Ukrainian / Bulgarian | 0.25 [0.21, 0.29], description | 0.24 [0.20, 0.28], description | 0.21 [0.19, 0.24] |
| Gemma-2-9B | Ukrainian / Bulgarian | 0.50 [0.44, 0.55] | 0.49 [0.43, 0.54] | 0.43 [0.39, 0.46] |
| Mistral-7B | Polish / German | 1.01 [0.95, 1.07] | 0.92 [0.87, 0.97] | 0.84 [0.79, 0.90] |

Most of the difference is the same language getting dearer in the sibling: own fall 35-39 % of it at 9B, 26-34 % at 7B. Languages neither sibling was taught differ too, by up to 0.57 at 7B; German there is not separated from Ukrainian. Under weights at 7B Ukrainian, taught to neither, differs by 0.58 [0.42, 0.73], more than German (0.50). After a correction for the confidence of the model the effect is 0.15, 0.38, 0.77 on NTREX (description).

**Limitations stated in the paper.** Cache in a simulator; base mode, not dialogue. Order of languages under weights: models up to 4B, one corpus. Siblings under weights: our grid, one corpus, no engine format; two of the three pairs come from the same producers. Siblings differ in the whole adaptation recipe, not only in language. English is the only original text, the others are translations. Polish and Czech NTREX windows contain no-break spaces (626 and 334), WMT24++ has none in these languages; same text, the five models with both corpora: Polish +0.78 on NTREX and +0.59 on WMT24++, Czech +0.71 and +0.64 (description). Cost in KL; on a task (number search, Qwen3-4B, 4-bit cache) no difference between languages is seen: Slavic minus English -0.7 points [-6.9, 5.4]. Causes are not shown.

**Closest work.** Iakovenko and Dupont (ESANN 2025): 4-bit weights, nine languages with Ukrainian, perplexity on parallel text normalized by the English token count; English loses least in 10 of 12 settings. Marchisio et al. 2024: accuracy by language after weight quantization. PN-Mix (EMNLP 2026): quantized cache, accuracy in five languages. "Equal Tokens, Unequal Losses" (anonymous, 2026): evicting cache tokens in eight languages. John et al. 2026: one adapted model against its parent, quantized weights, accuracy; adaptation gave no protection. We did not find a comparison of models adapted from one base to different languages under compression, or of the order of languages between weights and cache of one model.
