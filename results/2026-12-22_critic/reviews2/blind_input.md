# Paper under review (abstract and tables only; short or long paper, workshop on Slavic NLP)

**Abstract.** Quantizing the key-value (KV) cache saves memory during generation, but its cost is usually measured on English. We measure how many bits per cached number seven European languages (Ukrainian, Polish, Czech, Bulgarian, German, Turkish, Greek) need to lose as little as English does with 16 levels (4 bits), using parallel texts and a simulated rotated min-max quantizer on 15 language models of 1 to 4 billion parameters from 12 families. For the same text the seven languages need 0.66 more bits on average; 0.46 of this comes from longer tokenization and 0.20 remains beyond it. Within a model, languages that the model predicts worse need more bits once token counts are taken into account, and weight quantization orders the languages in the same way as cache quantization. We then ask whether a per-layer bit plan chosen on English serves other languages. In the three models measured so far the English plan beats uniform bits and a single key/value split at equal memory, but it keeps only part of the gain of a plan chosen on the language itself.

**Table 1.** Extra bits per cached number relative to English at 16 levels, NTREX, mean over families, 95 % interval over families where given. "Per token" sets the same loss per token instead of the same loss for the text.

| Language | same text, total | from more tokens | beyond token count | per token |
|---|---|---|---|---|
| DE | +0.37 [+0.31, +0.43] | +0.25 | +0.12 [+0.06, +0.18] | +0.15 |
| CS | +0.65 [+0.53, +0.76] | +0.36 | +0.29 [+0.19, +0.40] | +0.32 |
| PL | +0.74 [+0.60, +0.86] | +0.45 | +0.28 [+0.19, +0.39] | +0.31 |
| BG | +0.72 [+0.56, +0.87] | +0.52 | +0.20 [+0.08, +0.32] | +0.23 |
| UK | +0.68 [+0.52, +0.83] | +0.51 | +0.17 [+0.06, +0.29] | +0.20 |
| TR | +0.65 [+0.54, +0.75] | +0.36 | +0.29 [+0.20, +0.40] | +0.32 |
| EL | +0.81 [+0.58, +1.03] | +0.77 | +0.04 [-0.08, +0.19] | +0.11 |

**Table 2.** Regression of the per-token surcharge, with model constants, 6 families, 7 languages. Coefficient of ln(negative log-likelihood per character), in bits per ln unit.

| Specification | Coefficient |
|---|---|
| with ln(tokens per character) | +0.69 [+0.46, +0.91] |
| the same, with language constants | +0.88 [+0.44, +1.06] |
| without tokens per character | +0.33 [-0.01, +0.57] |
| surcharge produced by independent noise on the logits, no cache quantized | +0.29 (0.42 of the first row) |
| weights quantized instead of the cache | +0.89 [+0.74, +1.06] |

**Table 3.** Last column for llama-3.2-1b: mean of all seven languages. Per-layer bit plans at the memory of 16 uniform levels. Gain = uniform bits that would give the same loss reduction. Means of Ukrainian, Polish, Czech and Bulgarian, 95 % interval over text windows; plans are chosen on 16 windows of NTREX and tested on other windows.

| Model | corpus | surcharge | gain, English plan | gain, own-language plan | gain, one K/V split for all layers | English plan minus surcharge | English plan minus split | share of own-plan gain kept, equal calibration tokens |
|---|---|---|---|---|---|---|---|---|
| llama-3.2-1b | NTREX | 0.35 [0.28, 0.42] | 0.37 [0.35, 0.40] | 0.45 [0.42, 0.46] | 0.24 [0.21, 0.28] | 0.03 [-0.04, 0.09] | 0.13 [0.10, 0.16] | 0.88 [0.86, 0.92] |
| llama-3.2-1b | FLORES | 0.25 [0.19, 0.31] | 0.39 [0.38, 0.41] | 0.46 [0.44, 0.47] | 0.25 [0.23, 0.28] | 0.14 [0.08, 0.20] | 0.14 [0.12, 0.16] | 0.89 [0.87, 0.92] |
| qwen3-1.7b | NTREX | 0.24 [0.03, 0.42] | 1.28 [1.25, 1.32] | 1.36 [1.33, 1.39] | 0.69 [0.66, 0.72] | 1.05 [0.87, 1.25] | 0.59 [0.56, 0.62] | 0.95 [0.93, 0.96] |
| qwen3-1.7b | FLORES | 0.27 [0.23, 0.32] | 1.27 [1.24, 1.29] | 1.34 [1.32, 1.37] | 0.70 [0.68, 0.71] | 0.99 [0.94, 1.04] | 0.57 [0.54, 0.59] | 0.95 [0.93, 0.96] |
| salamandra-2b | NTREX | 0.08 [-0.01, 0.15] | 0.17 [0.13, 0.20] | 0.20 [0.18, 0.22] | 0.00 [0.00, 0.00] | 0.09 [0.01, 0.20] | 0.17 [0.13, 0.20] | 0.78 [0.70, 0.86] |

**Table 4.** Sibling models from one base (Gemma-3-4B). Surcharge in the BgGPT model (adapted to Bulgarian) minus the MamayLM model (adapted to Ukrainian).

| Language | NTREX | WMT24++ |
|---|---|---|
| Ukrainian | +0.26 [+0.17, +0.35] | +0.25 [+0.19, +0.31] |
| Bulgarian | -0.23 [-0.32, -0.13] | -0.23 [-0.31, -0.16] |
| other languages, range | -0.03 to +0.05 | -0.05 to +0.06 |

**Table 5.** Surcharge per token against context length, Llama-3.2-3B, mean of UK, PL, CS, DE, 24 documents.

| Context, tokens | 256 | 512 | 1024 | 2048 | 4096 |
|---|---|---|---|---|---|
| Surcharge, bits | +0.21 | +0.17 | +0.12 | +0.09 | +0.12 |
