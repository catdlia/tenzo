# Paper under review (abstract and tables only; short or long paper, workshop on Slavic NLP)

**Working title.** Same Text, Higher Price: Compressing Weights and Cache across Languages

**Abstract.** Quantization saves memory, but its cost is usually measured on English. We measure how many bits per number seven European languages (Ukrainian, Polish, Czech, Bulgarian, German, Turkish, Greek) need to lose as little as English does with 16 levels (4 bits), on parallel texts, with a simulated rotated min-max quantizer applied to the key-value cache of 16 base models of 1 to 4 billion parameters and to the weights of six of them. For the same text the seven languages need 0.66 more bits per cached number on average and 0.75 more bits per weight; about two thirds of this comes from longer tokenization. Within a model, weights and cache make the same languages expensive, while the order differs between models. In one pair of models adapted from the same base to Ukrainian and to Bulgarian, each language is cheaper in the model adapted to it. Finally, for the cache, a per-layer bit plan chosen on English gives 9 % more loss than a plan chosen on the target language, on average over four Slavic languages, in each of six models; whether a plan helps at all can be told from English calibration data.

**Table 1.** Extra bits per cached number relative to English at 16 levels, NTREX, mean over 12 families with 95 % interval over families. "Per token" sets the same loss per token instead of the same loss for the text. None of the 112 model-language cells (16 models) is below zero for the same text.

| Language | same text, total | from more tokens | beyond token count | per token |
|---|---|---|---|---|
| DE | +0.37 [+0.31, +0.43] | +0.25 | +0.12 [+0.06, +0.18] | +0.15 |
| CS | +0.65 [+0.53, +0.76] | +0.36 | +0.29 [+0.19, +0.40] | +0.32 |
| PL | +0.74 [+0.60, +0.86] | +0.45 | +0.28 [+0.19, +0.39] | +0.31 |
| BG | +0.72 [+0.56, +0.87] | +0.52 | +0.20 [+0.08, +0.32] | +0.23 |
| UK | +0.68 [+0.52, +0.83] | +0.51 | +0.17 [+0.06, +0.29] | +0.20 |
| TR | +0.65 [+0.54, +0.75] | +0.36 | +0.29 [+0.20, +0.40] | +0.32 |
| EL | +0.81 [+0.58, +1.03] | +0.77 | +0.04 [-0.08, +0.19] | +0.11 |

After a Bonferroni correction for seven languages the "beyond token count" part is above zero for DE, CS, PL and TR, not for UK, BG and EL; the "same text" total is above zero for all seven. Beyond token count the four Slavic languages are cheaper than Turkish (-0.06 [-0.10, -0.01]).

**Table 2.** Weights and cache in the same six models (six families), the same uniform quantization grid for both, NTREX, seven languages.

| Quantity | cache | weights |
|---|---|---|
| extra bits for the same text, mean of seven languages | +0.71 [+0.52, +0.87] | +0.75 [+0.59, +0.89] |
| cells below zero | 0 of 42 | 0 of 42 |

Correlation over languages within a model, per-token extra bits, weights against cache: mean +0.86 [+0.64, +0.97]; by model 0.98, 0.99, 0.95, 0.96, 0.88, 0.41 (TinyLlama). Weights against the cache of *other* models: 0.37. Equal isotropic noise on the last hidden state, which knows nothing about weights or cache: 0.38 [-0.02, 0.74] with the cache, 0.58 [0.36, 0.77] with the weights. After removing what this noise explains, weights and cache still correlate at 0.88 [0.76, 0.96].

**Table 3.** Regression of the per-token extra bits, with model constants, 6 families, 7 languages. Coefficient of ln(negative log-likelihood per character) with ln(tokens per character) in the model.

| Source of the damage | Coefficient |
|---|---|
| cache quantized | +0.69 [+0.46, +0.91] |
| weights quantized | +0.89 [+0.74, +1.06] |
| equal noise on the last hidden state, nothing quantized | +0.89 |
| equal noise on the logits, nothing quantized | +0.29 |

**Table 4.** Sibling models continued from one base (Gemma-3-4B), cache only. Extra bits in the BgGPT model (adapted to Bulgarian) minus the MamayLM model (adapted to Ukrainian). In another adapted model we examined, Qra-1B (Polish), no such drop was found.

| Language | NTREX | WMT24++ |
|---|---|---|
| Ukrainian | +0.26 [+0.17, +0.35] | +0.25 [+0.19, +0.31] |
| Bulgarian | -0.23 [-0.32, -0.13] | -0.23 [-0.31, -0.16] |
| other languages, range | -0.03 to +0.05 | -0.05 to +0.06 |

**Table 5.** Per-layer bit plans for the cache at the memory of 16 uniform levels, chosen on 16 windows of NTREX and tested on other windows. Gain = uniform bits that would give the same loss reduction. Means of Ukrainian, Polish, Czech and Bulgarian, 95 % interval over text windows. "One split" = one bit width for all keys and one for all values. "Simple rule" = one split plus 9 bits for the keys of layer 0. Last column: ln of the ratio of losses, English plan to own-language plan, both chosen on the same number of tokens.

| Model | corpus | extra bits per token | gain, English plan | English plan minus one split | English plan minus simple rule | English plan vs own-language plan, ln loss |
|---|---|---|---|---|---|---|
| qwen3-1.7b | NTREX | 0.24 [0.03, 0.42] | 1.28 [1.25, 1.32] | 0.59 [0.56, 0.62] | 0.40 [0.37, 0.42] | 0.10 [0.08, 0.13] |
| qwen3-1.7b | FLORES | 0.27 [0.23, 0.32] | 1.27 [1.24, 1.29] | 0.57 [0.54, 0.59] | 0.40 [0.37, 0.41] | 0.10 [0.07, 0.14] |
| granite-3.3-2b | NTREX | 0.47 [0.36, 0.59] | 0.70 [0.68, 0.72] | 0.28 [0.25, 0.30] | 0.29 [0.26, 0.31] | 0.09 [0.06, 0.12] |
| granite-3.3-2b | FLORES | 0.42 [0.34, 0.50] | 0.74 [0.72, 0.76] | 0.29 [0.27, 0.31] | 0.29 [0.27, 0.32] | 0.09 [0.06, 0.11] |
| llama-3.2-1b | NTREX | 0.35 [0.28, 0.42] | 0.37 [0.35, 0.40] | 0.13 [0.10, 0.16] | 0.13 [0.10, 0.16] | 0.07 [0.04, 0.10] |
| llama-3.2-1b | FLORES | 0.25 [0.19, 0.31] | 0.39 [0.38, 0.41] | 0.14 [0.12, 0.16] | 0.14 [0.13, 0.15] | 0.06 [0.04, 0.08] |
| salamandra-2b | NTREX | 0.08 [-0.01, 0.15] | 0.17 [0.13, 0.20] | 0.17 [0.13, 0.20] | 0.20 [0.17, 0.22] | 0.07 [0.04, 0.09] |
| salamandra-2b | FLORES | 0.12 [0.08, 0.15] | 0.19 [0.17, 0.20] | 0.19 [0.17, 0.20] | 0.19 [0.17, 0.21] | 0.02 [0.00, 0.04] |
| eurollm-1.7b | NTREX | 0.06 [-0.02, 0.14] | 0.03 [0.01, 0.05] | 0.03 [0.01, 0.05] | not measured | 0.08 [0.05, 0.12] |
| eurollm-1.7b | FLORES | 0.08 [0.03, 0.12] | 0.03 [0.01, 0.06] | 0.03 [0.01, 0.06] | not measured | 0.06 [0.03, 0.08] |
| gemma-2-2b-it | NTREX | 0.28 [0.18, 0.39] | -0.03 [-0.05, -0.01] | -0.03 [-0.05, -0.01] | 0.05 [0.03, 0.08] | 0.10 [0.06, 0.13] |
| gemma-2-2b-it | FLORES | 0.27 [0.20, 0.34] | -0.03 [-0.04, -0.01] | -0.03 [-0.04, -0.01] | 0.08 [0.05, 0.10] | 0.11 [0.08, 0.15] |

Last column, mean over the six models with a t interval: NTREX 0.085 [0.071, 0.100], FLORES 0.074 [0.037, 0.111]; Czech on FLORES 0.02. Our rule fixed before the data asked the English plan to keep at least 80 % of the gain of the own-language plan for every Slavic language (median over models, NTREX): Polish 90 %, Czech 96 %, Ukrainian 76 %, Bulgarian 79.9 %. The rule is not met.

**Table 6.** Forecast of the gain on English from the sensitivities of single layers on English calibration windows, written down before the test was opened (for Granite the test had already been run, but not looked at). ln loss.

| Model | forecast | gain, English | gain, four Slavic languages |
|---|---|---|---|
| gemma-2-2b-it | 0.03 | 0.00 | -0.05 |
| granite-3.3-2b | 0.91 | 0.91 | 1.06 |

**Not done.** Real weight formats (GPTQ, AWQ, GGUF); models above 4B; a downstream task. Context length: extra bits per token do not grow from 256 to 4096 tokens in the one model measured.
