# Submission B (long paper, 8 pages). Workshop on Slavic NLP. Plan with claims and tables; no full text exists yet

**Working title.** The Language a Model Was Adapted to Becomes Relatively Cheaper to Compress

**Claims**
1. A language a model was further trained on is relatively cheaper to compress than the same language in a sibling that was trained further on another language from the same base. This holds for the cache and for the weights on three bases of two families.
2. At 7B and 9B most of this difference is the language getting dearer in the sibling; the smaller part is the language getting cheaper in the adapted model. At 4B the answer depends on the base chosen.
3. The surcharge against English itself comes mostly from the number of tokens, and the order of languages, per token, is similar for weights and cache at about 4 bits in five of six models up to 4B.

**Measure.** KL divergence between the uncompressed and the compressed model on 32 parallel windows of NTREX (eight languages: English, German, Czech, Polish, Bulgarian, Ukrainian, Turkish, Greek); WMT24++ as a second corpus where stated. Unit: bits per cached number at which a language loses as much as English does at 16 levels (4 bits), minus 4 ("surcharge"). Cache: simulated uniform grid after a rotation. Weights: the same grid, or the Q4_K_M format of llama.cpp. The first sibling pair (Gemma-3-4B, cache, both corpora) was found after the data; the rule for repeating it was written because of it and before the data of every other sibling row. Rules for the pairs and for the order of languages were also written before their data; the pool of 19 models and all items marked "description" came after. Intervals are 95 %.

**Plan.** Title and abstract 0.45 page; introduction 0.75; related work 0.65; measure and data 0.95; claims 1 and 2 with Table 1 and a figure 2.05; what the surcharge consists of, with a figure 1.05; order of languages in weights and cache, with Table 2 1.0; where it may not hold 0.5; conclusion 0.25. Limitations outside the limit.

**Table 1. Siblings: how many bits cheaper a taught language is than in the sibling, mean of the two languages.** Same text, same language, same tokenizer on both sides, so token counts and the text itself are identical; the shift of the English reference cancels only in the mean of the two languages. The recipe of the adaptation and the confidence of the model do not cancel. Intervals describe texts, not adaptations: there are three pairs, two of them on Gemma from the same producers.

| Base | Taught languages of the two siblings | Cache, NTREX | Cache, WMT24++ | Weights, NTREX |
|---|---|---|---|---|
| Gemma-3-4B | Ukrainian / Bulgarian | 0.25 [0.21, 0.29], description | 0.24 [0.20, 0.28], description | 0.21 [0.19, 0.24] |
| Gemma-2-9B | Ukrainian / Bulgarian | 0.50 [0.44, 0.55] | 0.49 [0.43, 0.54] | 0.43 [0.39, 0.46] |
| Mistral-7B | Polish / German | 1.01 [0.95, 1.07] | 0.92 [0.87, 0.97] | 0.84 [0.79, 0.90] |

By language, cache, NTREX: 9B Ukrainian 0.54, Bulgarian 0.45; 7B Polish 1.36 [1.23, 1.47], German 0.66 [0.54, 0.80]. The last two are uneven because of the English reference: without it (half log2 of the KL per token, description) Polish 1.02 [0.88, 1.17], German 1.12 [1.04, 1.21]. Weights, 7B: Polish 1.19 [1.04, 1.33], German 0.50 [0.39, 0.61]; without the English reference 0.99 and 1.00 (description). Rule written in advance, all rows except the two marked "description": "repeated".

**Confidence of the model** (description). After a correction for output sensitivity the effect at 4B, 9B and 7B is 0.15 [0.11, 0.19], 0.38 [0.32, 0.43], 0.77 [0.71, 0.84] on NTREX and 0.16, 0.40, 0.71 on WMT24++: 19-40 % of it may be a change of confidence.

**Who pays.** Against the base at 16 levels, half log2 of the KL, 7B: the taught language falls by 0.28 [0.21, 0.35], the same language in the sibling rises by 0.79 [0.74, 0.85]. The own fall is 26-34 % of the difference at 7B, 35-39 % at 9B, 40 % under weights at 9B; under weights at 7B the base is not measured. At 4B the KL of all languages fell 4-6 times against the instruction-tuned base; against the pretrained base the taught language also became dearer, less than the others.

**Languages neither sibling was taught** differ too: at 7B, German-taught minus Polish-taught sibling: Ukrainian -0.57, Bulgarian -0.29, Greek -0.22, Czech +0.18, Turkish +0.32. German is not separated from Ukrainian. Under weights at 7B (only Ukrainian measured) the difference is -0.58 [-0.73, -0.42]; German minus Ukrainian is -0.08 [-0.17, 0.02], so a check written in advance for German alone was not passed, and the claim rests on the mean of the pair. The largest difference built from two untaught languages is 0.45 (NTREX) and 0.39 (WMT24++) against 1.01 and 0.92 for the taught ones (description). Against the base, exactly one language became cheaper in each of the two 7B models, the taught one; the other seven became dearer (description). At 9B up to 0.06, except Turkish -0.55, which one NTREX window makes (-0.12 without it).

**Nine pairs of base and adapted model, four taught languages.** The surcharge of the taught language falls more than that of the others by +0.55 [0.33, 0.80] on NTREX and +0.52 [0.29, 0.80] on WMT24++ (eight pairs); positive in every pair; without Gemma bases (four pairs) +0.79 [0.40, 1.15]. Six of the nine pairs are the siblings themselves, so this is not separate evidence; the other three give +0.25 (Qra-1B), +0.57 (BgGPT-2.6B) and +0.80 (PLLuM-8B) on NTREX, two of them +0.29 and +0.56 on WMT24++. In one pair (Qra-1B, Polish) the taught language itself did not get cheaper. After an estimate of output sensitivity is removed, the rule is met with nine pairs; it was undetermined with the first seven.

**What the surcharge consists of.** 19 models up to 14B, 13 families, same text: +0.64 [0.53, 0.75] bits against English on average, a share of 0.65-0.73 from the number of tokens. The rest, +0.17 [0.09, 0.27], is relative to English and uneven: near zero for Greek, below zero in 33 of 133 cells, +0.07 [-0.01, 0.18] against German as the reference. Per token the rule written in advance for Ukrainian (12 models) ended "undetermined", +0.14 [-0.01, 0.30]. Not specific to Slavic languages (Slavic minus Turkish +0.01). The sign per token is reversed in Qwen3-14B and Gemma-3-12B. Outside the pool, Gemma-3-27B: +0.03 [-0.16, 0.26], or +0.18 [0.07, 0.28] without one English window; all 24 models (the 19, this one and four more of 10-14B: OLMo-2-13B, Falcon3-10B, Mistral-Nemo, Phi-4; description): +0.65 [0.52, 0.77].

**Table 2. KL for the same text relative to English (= 1), geometric mean of seven languages, and the correlation r of the order of the languages (per token) with the cache**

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

**Limitations stated in the paper.** Cache in a simulator; base mode, not dialogue. Order of languages under weights: models up to 4B, one corpus. Siblings under weights: our grid, one corpus, no engine format; two of the three pairs come from the same producers. Siblings differ in the whole adaptation recipe, not only in language. English is the only original text, the others are translations. Polish and Czech NTREX windows contain no-break spaces (626 and 334), WMT24++ has none in these languages; same text, the five models with both corpora: Polish +0.78 on NTREX and +0.59 on WMT24++, Czech +0.71 and +0.64 (description). Cost in KL; on a task (number search, Qwen3-4B, 4-bit cache) no difference between languages is seen: Slavic minus English -0.7 points [-6.9, 5.4]. Causes are not shown.

**Closest work.** Iakovenko and Dupont (ESANN 2025): 4-bit weights, nine languages with Ukrainian, perplexity on parallel text normalized by the English token count; English loses least in 10 of 12 settings. Marchisio et al. 2024: accuracy by language after weight quantization. PN-Mix (EMNLP 2026): quantized cache, accuracy in five languages. "Equal Tokens, Unequal Losses" (anonymous, 2026): evicting cache tokens in eight languages. John et al. 2026: one adapted model against its parent, quantized weights, accuracy; adaptation gave no protection in absolute accuracy; here the claim is about relative cost. We did not find a comparison of models adapted from one base to different languages under compression, or of the order of languages between weights and cache of one model.
