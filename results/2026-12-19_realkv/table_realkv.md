| model | engine / backend / weights / threads | V2 | corpus (L − EN) | K/V | KV KiB/token | rel. loss EN, % | rel. loss L, % | R, pp |
|---|---|---|---|---|---|---|---|---|
| bggpt-gemma-2-9b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 336.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| bggpt-gemma-2-9b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 178.5 | 0.01 [-0.02, 0.03] | 0.01 [-0.05, 0.06] | 0.00 [-0.05, 0.06] |
| bggpt-gemma-2-9b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 94.5 | 0.09 [-0.00, 0.18] | 0.27 [0.09, 0.47] | 0.19 [0.00, 0.38] |
| bggpt-gemma-2-9b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 215.2 | -0.01 [-0.09, 0.08] | 0.01 [-0.16, 0.18] | 0.02 [-0.17, 0.21] |
| bggpt-gemma-2-9b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 215.2 | 0.08 [-0.01, 0.16] | 0.17 [0.04, 0.31] | 0.09 [-0.04, 0.23] |
| bggpt-gemma-2-9b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q8_0 | 136.5 | 0.04 [-0.02, 0.11] | -0.00 [-0.13, 0.12] | -0.05 [-0.19, 0.10] |
| bggpt-gemma-2-9b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 136.5 | 0.10 [0.02, 0.20] | 0.12 [-0.08, 0.28] | 0.02 [-0.18, 0.19] |
| bggpt-gemma-2-9b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q5_1/q5_1 | 126.0 | 0.05 [0.00, 0.10] | -0.05 [-0.15, 0.05] | -0.10 [-0.21, 0.00] |
| eurollm-1.7b | llama.cpp 7b923e60a / cpu / q8_0 / 6 | passed | flores32 (UK) | f16/f16 | 96.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| eurollm-1.7b | llama.cpp 7b923e60a / cpu / q8_0 / 6 | passed | flores32 (UK) | q8_0/q8_0 | 51.0 | 0.02 [-0.03, 0.08] | 0.06 [0.03, 0.10] | 0.04 [-0.03, 0.11] |
| eurollm-1.7b | llama.cpp 7b923e60a / cpu / q8_0 / 6 | passed | flores32 (UK) | q4_0/q4_0 | 27.0 | 0.25 [0.11, 0.40] | 0.31 [0.14, 0.49] | 0.06 [-0.13, 0.25] |
| eurollm-1.7b | llama.cpp 7b923e60a / cpu / q8_0 / 6 | passed | flores32 (UK) | q4_0/f16 | 61.5 | 0.26 [0.08, 0.45] | 0.41 [0.23, 0.58] | 0.15 [-0.11, 0.40] |
| eurollm-1.7b | llama.cpp 7b923e60a / cpu / q8_0 / 6 | passed | flores32 (UK) | f16/q4_0 | 61.5 | -0.04 [-0.16, 0.08] | -0.11 [-0.21, -0.01] | -0.07 [-0.24, 0.09] |
| eurollm-1.7b | llama.cpp 7b923e60a / cpu / q8_0 / 6 | passed | flores32 (UK) | q4_0/q8_0 | 39.0 | 0.25 [0.08, 0.42] | 0.41 [0.22, 0.60] | 0.16 [-0.06, 0.41] |
| eurollm-1.7b | llama.cpp 7b923e60a / cpu / q8_0 / 6 | passed | flores32 (UK) | q8_0/q4_0 | 39.0 | -0.14 [-0.25, -0.03] | -0.07 [-0.17, 0.02] | 0.07 [-0.10, 0.23] |
| gemma-2-9b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 336.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| gemma-2-9b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 178.5 | -0.00 [-0.04, 0.03] | -0.03 [-0.06, 0.00] | -0.02 [-0.07, 0.02] |
| gemma-2-9b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 94.5 | 0.14 [0.06, 0.22] | 0.14 [0.03, 0.24] | -0.00 [-0.14, 0.15] |
| gemma-2-9b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 215.2 | 0.04 [-0.05, 0.12] | 0.05 [-0.02, 0.13] | 0.02 [-0.10, 0.13] |
| gemma-2-9b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 215.2 | 0.05 [-0.00, 0.11] | 0.09 [-0.00, 0.18] | 0.04 [-0.08, 0.15] |
| gemma-2-9b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q8_0 | 136.5 | 0.05 [-0.04, 0.14] | 0.02 [-0.06, 0.09] | -0.04 [-0.14, 0.06] |
| gemma-2-9b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 136.5 | 0.06 [0.01, 0.11] | 0.09 [0.02, 0.17] | 0.04 [-0.05, 0.12] |
| gemma-2-9b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q5_1/q5_1 | 126.0 | -0.02 [-0.07, 0.04] | 0.03 [-0.03, 0.09] | 0.04 [-0.03, 0.11] |
| mamaylm-gemma-2-9b-it-v0.1 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 336.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mamaylm-gemma-2-9b-it-v0.1 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 178.5 | -0.04 [-0.06, -0.01] | 0.01 [-0.03, 0.05] | 0.05 [-0.00, 0.09] |
| mamaylm-gemma-2-9b-it-v0.1 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 94.5 | 0.05 [-0.07, 0.16] | 0.10 [0.02, 0.18] | 0.05 [-0.08, 0.19] |
| mamaylm-gemma-2-9b-it-v0.1 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 215.2 | -0.04 [-0.10, 0.02] | 0.13 [0.05, 0.21] | 0.17 [0.07, 0.28] |
| mamaylm-gemma-2-9b-it-v0.1 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 215.2 | 0.06 [-0.00, 0.13] | 0.01 [-0.07, 0.09] | -0.05 [-0.16, 0.05] |
| mamaylm-gemma-2-9b-it-v0.1 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q8_0 | 136.5 | -0.07 [-0.17, 0.02] | 0.07 [-0.01, 0.14] | 0.14 [0.03, 0.24] |
| mamaylm-gemma-2-9b-it-v0.1 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 136.5 | 0.00 [-0.07, 0.07] | 0.05 [-0.03, 0.13] | 0.05 [-0.05, 0.14] |
| mamaylm-gemma-2-9b-it-v0.1 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q5_1/q5_1 | 126.0 | -0.03 [-0.08, 0.02] | 0.00 [-0.06, 0.06] | 0.03 [-0.03, 0.11] |
| qwen2.5-1.5b-iq4nl | llama.cpp 7b923e60a / cpu / q8_0 / 4 | n/a-exploratory | flores32 (UK) | f16/f16 | 28.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| qwen2.5-1.5b-iq4nl | llama.cpp 7b923e60a / cpu / q8_0 / 4 | n/a-exploratory | flores32 (UK) | iq4_nl/iq4_nl | 7.9 | 143.72 [135.72, 151.87] | 181.82 [174.04, 189.62] | 38.10 [28.76, 47.23] |
| qwen2.5-1.5b-iq4nl | llama.cpp 7b923e60a / cpu / q8_0 / 4 | n/a-exploratory | flores32 (UK) | iq4_nl/f16 | 17.9 | 143.93 [136.00, 152.01] | 183.41 [175.61, 191.31] | 39.48 [29.68, 49.31] |
| qwen2.5-1.5b-iq4nl | llama.cpp 7b923e60a / cpu / q8_0 / 4 | n/a-exploratory | flores32 (UK) | f16/iq4_nl | 17.9 | 0.11 [-0.02, 0.24] | 0.23 [0.08, 0.39] | 0.12 [-0.07, 0.32] |
| qwen2.5-1.5b-iq4nl | llama.cpp 7b923e60a / cpu / q8_0 / 4 | n/a-exploratory | flores32 (UK) | iq4_nl/q8_0 | 11.4 | 144.31 [136.29, 152.69] | 182.23 [174.38, 190.09] | 37.91 [28.07, 47.58] |
| qwen2.5-1.5b-iq4nl | llama.cpp 7b923e60a / cpu / q8_0 / 4 | n/a-exploratory | flores32 (UK) | q8_0/iq4_nl | 11.4 | 0.15 [0.02, 0.27] | 0.61 [0.43, 0.79] | 0.46 [0.26, 0.67] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / f16 / 4 | passed | flores32 (UK) | f16/f16 | 28.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / f16 / 4 | passed | flores32 (UK) | q8_0/q8_0 | 14.9 | 0.02 [-0.06, 0.10] | 0.34 [0.21, 0.48] | 0.32 [0.16, 0.49] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / f16 / 4 | passed | flores32 (UK) | q4_0/q4_0 | 7.9 | 141.28 [131.80, 150.60] | 180.50 [174.01, 186.90] | 39.22 [27.87, 50.10] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / f16 / 4 | passed | flores32 (UK) | q4_0/f16 | 17.9 | 139.28 [130.37, 148.03] | 179.40 [172.52, 186.14] | 40.12 [28.91, 50.63] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / f16 / 4 | passed | flores32 (UK) | f16/q4_0 | 17.9 | 0.08 [-0.01, 0.17] | 0.33 [0.16, 0.51] | 0.25 [0.07, 0.43] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / f16 / 4 | passed | flores32 (UK) | q4_0/q8_0 | 11.4 | 139.68 [130.56, 148.59] | 179.70 [172.77, 186.50] | 40.02 [28.89, 50.48] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / f16 / 4 | passed | flores32 (UK) | q8_0/q4_0 | 11.4 | 0.16 [0.02, 0.30] | 0.69 [0.47, 0.92] | 0.53 [0.28, 0.79] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / q4_k_m / 4 | n/a-exploratory | flores32 (UK) | f16/f16 | 28.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / q4_k_m / 4 | n/a-exploratory | flores32 (UK) | q8_0/q8_0 | 14.9 | 0.09 [-0.14, 0.32] | 0.27 [0.06, 0.47] | 0.18 [-0.19, 0.51] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / q4_k_m / 4 | n/a-exploratory | flores32 (UK) | q4_0/q4_0 | 7.9 | 145.66 [136.53, 154.48] | 172.97 [166.94, 178.92] | 27.31 [16.72, 37.53] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / q4_k_m / 4 | n/a-exploratory | flores32 (UK) | q4_0/f16 | 17.9 | 143.92 [134.94, 152.54] | 171.71 [165.70, 177.76] | 27.79 [17.23, 37.84] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / q4_k_m / 4 | n/a-exploratory | flores32 (UK) | f16/q4_0 | 17.9 | 0.21 [-0.02, 0.42] | 0.38 [0.14, 0.60] | 0.17 [-0.18, 0.51] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / q4_k_m / 4 | n/a-exploratory | flores32 (UK) | q4_0/q8_0 | 11.4 | 143.93 [135.03, 152.60] | 171.81 [165.85, 177.78] | 27.89 [17.45, 37.96] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / q4_k_m / 4 | n/a-exploratory | flores32 (UK) | q8_0/q4_0 | 11.4 | 0.17 [-0.08, 0.43] | 0.69 [0.45, 0.92] | 0.52 [0.12, 0.92] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / q8_0 / 6 | passed | flores32 (UK) | f16/f16 | 28.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / q8_0 / 6 | passed | flores32 (UK) | q8_0/q8_0 | 14.9 | 0.03 [-0.06, 0.13] | 0.27 [0.14, 0.40] | 0.24 [0.06, 0.41] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / q8_0 / 6 | passed | flores32 (UK) | q4_0/q4_0 | 7.9 | 138.95 [130.22, 147.54] | 178.53 [171.80, 185.20] | 39.58 [29.26, 49.35] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / q8_0 / 6 | passed | flores32 (UK) | q4_0/f16 | 17.9 | 138.07 [129.38, 146.60] | 178.81 [172.05, 185.51] | 40.74 [30.55, 50.30] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / q8_0 / 6 | passed | flores32 (UK) | f16/q4_0 | 17.9 | -0.00 [-0.11, 0.10] | 0.22 [0.06, 0.39] | 0.22 [0.04, 0.41] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / q8_0 / 6 | passed | flores32 (UK) | q4_0/q8_0 | 11.4 | 137.86 [129.15, 146.42] | 178.90 [172.14, 185.55] | 41.03 [30.66, 50.77] |
| qwen2.5-1.5b | llama.cpp 7b923e60a / cpu / q8_0 / 6 | passed | flores32 (UK) | q8_0/q4_0 | 11.4 | 0.12 [-0.05, 0.29] | 0.51 [0.30, 0.72] | 0.38 [0.11, 0.66] |
| qwen2.5-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | failed | flores32 (UK) | f16/f16 | 56.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| qwen2.5-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | failed | flores32 (UK) | q8_0/q8_0 | 29.8 | 0.02 [-0.05, 0.08] | 0.02 [-0.05, 0.08] | 0.00 [-0.09, 0.10] |
| qwen2.5-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | failed | flores32 (UK) | q4_0/q4_0 | 15.8 | 150.37 [140.73, 159.78] | 240.07 [227.25, 253.00] | 89.70 [74.95, 103.63] |
| qwen2.5-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | failed | flores32 (UK) | q4_0/f16 | 35.9 | 149.09 [139.64, 158.26] | 238.82 [225.92, 251.86] | 89.73 [75.35, 103.40] |
| qwen2.5-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | failed | flores32 (UK) | f16/q4_0 | 35.9 | 0.14 [0.04, 0.24] | 0.09 [0.02, 0.16] | -0.05 [-0.17, 0.08] |
| qwen2.5-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | failed | flores32 (UK) | q4_0/q8_0 | 22.8 | 149.16 [139.76, 158.27] | 238.79 [226.03, 251.73] | 89.63 [74.89, 103.45] |
| qwen2.5-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | failed | flores32 (UK) | q8_0/q4_0 | 22.8 | 0.13 [0.02, 0.25] | 0.10 [-0.01, 0.21] | -0.03 [-0.16, 0.11] |
| qwen2.5-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | failed | flores32 (UK) | q5_1/q5_1 | 21.0 | 39.16 [34.10, 45.01] | 92.65 [88.48, 96.93] | 53.48 [47.51, 59.34] |
| bggpt-gemma-2-9b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | f16/f16 | 336.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| bggpt-gemma-2-9b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q8_0 | 178.5 | -0.01 [-0.04, 0.01] | 0.03 [-0.00, 0.05] | 0.04 [0.00, 0.07] |
| bggpt-gemma-2-9b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/q4_0 | 94.5 | 0.01 [-0.06, 0.09] | 0.05 [-0.03, 0.12] | 0.03 [-0.09, 0.16] |
| bggpt-gemma-2-9b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/f16 | 215.2 | 0.02 [-0.03, 0.07] | 0.08 [0.02, 0.14] | 0.06 [-0.01, 0.14] |
| bggpt-gemma-2-9b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | f16/q4_0 | 215.2 | 0.02 [-0.03, 0.08] | 0.03 [-0.03, 0.09] | 0.00 [-0.08, 0.09] |
| bggpt-gemma-2-9b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/q8_0 | 136.5 | -0.01 [-0.06, 0.05] | 0.07 [0.01, 0.14] | 0.08 [-0.00, 0.17] |
| bggpt-gemma-2-9b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q4_0 | 136.5 | 0.03 [-0.02, 0.08] | 0.04 [-0.01, 0.10] | 0.01 [-0.06, 0.08] |
| bggpt-gemma-2-9b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q5_1/q5_1 | 126.0 | -0.04 [-0.07, -0.01] | 0.00 [-0.03, 0.04] | 0.05 [-0.01, 0.09] |
| gemma-2-9b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | f16/f16 | 336.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| gemma-2-9b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q8_0 | 178.5 | -0.00 [-0.02, 0.01] | -0.01 [-0.03, 0.02] | -0.00 [-0.04, 0.03] |
| gemma-2-9b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/q4_0 | 94.5 | 0.01 [-0.05, 0.07] | -0.07 [-0.16, 0.03] | -0.08 [-0.18, 0.03] |
| gemma-2-9b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/f16 | 215.2 | 0.01 [-0.04, 0.06] | -0.06 [-0.12, 0.01] | -0.06 [-0.14, 0.01] |
| gemma-2-9b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | f16/q4_0 | 215.2 | -0.01 [-0.05, 0.03] | -0.01 [-0.07, 0.05] | -0.00 [-0.07, 0.07] |
| gemma-2-9b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/q8_0 | 136.5 | -0.02 [-0.06, 0.02] | -0.06 [-0.12, -0.01] | -0.04 [-0.11, 0.02] |
| gemma-2-9b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q4_0 | 136.5 | 0.02 [-0.02, 0.07] | -0.02 [-0.08, 0.04] | -0.04 [-0.12, 0.03] |
| gemma-2-9b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q5_1/q5_1 | 126.0 | 0.00 [-0.03, 0.04] | 0.02 [-0.03, 0.07] | 0.02 [-0.04, 0.08] |
| mamaylm-gemma-2-9b-it-v0.1 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | f16/f16 | 336.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mamaylm-gemma-2-9b-it-v0.1 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q8_0 | 178.5 | -0.01 [-0.03, 0.01] | 0.01 [-0.03, 0.04] | 0.02 [-0.02, 0.05] |
| mamaylm-gemma-2-9b-it-v0.1 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/q4_0 | 94.5 | 0.05 [-0.03, 0.12] | 0.26 [0.16, 0.36] | 0.21 [0.09, 0.33] |
| mamaylm-gemma-2-9b-it-v0.1 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/f16 | 215.2 | 0.03 [-0.03, 0.07] | 0.09 [0.02, 0.16] | 0.07 [-0.01, 0.14] |
| mamaylm-gemma-2-9b-it-v0.1 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | f16/q4_0 | 215.2 | 0.05 [0.01, 0.09] | 0.04 [-0.03, 0.11] | -0.01 [-0.09, 0.06] |
| mamaylm-gemma-2-9b-it-v0.1 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/q8_0 | 136.5 | 0.03 [-0.02, 0.09] | 0.06 [-0.03, 0.14] | 0.02 [-0.07, 0.11] |
| mamaylm-gemma-2-9b-it-v0.1 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q4_0 | 136.5 | 0.06 [0.01, 0.10] | 0.04 [-0.02, 0.10] | -0.02 [-0.10, 0.06] |
| mamaylm-gemma-2-9b-it-v0.1 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q5_1/q5_1 | 126.0 | 0.04 [-0.00, 0.07] | 0.05 [-0.00, 0.10] | 0.01 [-0.05, 0.07] |

| run | V2 | P1 q8_0/q8_0 | P2 q4_0/q4_0 | P3 ΔR (V-only − K-only) | P4 ΔR (protect K − protect V) |
|---|---|---|---|---|---|
| flores32/bggpt-gemma-2-9b-it-v1.0.cuda.q8_0 | passed | confirmed: R = 0.00 [-0.05, 0.06] | confirmed: R = 0.19 [0.00, 0.38] | inconclusive: 0.08 [-0.12, 0.27] | inconclusive: 0.07 [-0.13, 0.25] |
| flores32/eurollm-1.7b.cpu.q8_0 | passed | confirmed: R = 0.04 [-0.03, 0.11] | inconclusive: R = 0.06 [-0.13, 0.25] | inconclusive: -0.22 [-0.53, 0.12] | inconclusive: -0.09 [-0.38, 0.20] |
| flores32/gemma-2-9b-it.cuda.q8_0 | passed | confirmed: R = -0.02 [-0.07, 0.02] | inconclusive: R = -0.00 [-0.14, 0.15] | inconclusive: 0.02 [-0.11, 0.16] | inconclusive: 0.08 [-0.05, 0.21] |
| flores32/mamaylm-gemma-2-9b-it-v0.1.cuda.q8_0 | passed | confirmed: R = 0.05 [-0.00, 0.09] | inconclusive: R = 0.05 [-0.08, 0.19] | refuted: -0.22 [-0.38, -0.08] | inconclusive: -0.09 [-0.22, 0.03] |
| flores32/qwen2.5-1.5b-iq4nl.cpu.q8_0 | n/a-exploratory | exploratory, not counted: not evaluated | exploratory, not counted: not evaluated | exploratory, not counted: not evaluated | exploratory, not counted: not evaluated |
| flores32/qwen2.5-1.5b.cpu.f16 | passed | inconclusive: R = 0.32 [0.16, 0.49] | confirmed: R = 39.22 [27.87, 50.10] | refuted: -39.87 [-50.38, -28.66] | refuted: -39.49 [-49.92, -28.47] |
| flores32/qwen2.5-1.5b.cpu.q4_k_m | n/a-exploratory | exploratory, not counted: inconclusive: R = 0.18 [-0.19, 0.51] | exploratory, not counted: confirmed: R = 27.31 [16.72, 37.53] | exploratory, not counted: refuted: -27.62 [-37.61, -17.22] | exploratory, not counted: refuted: -27.36 [-37.30, -17.10] |
| flores32/qwen2.5-1.5b.cpu.q8_0 | passed | inconclusive: R = 0.24 [0.06, 0.41] | confirmed: R = 39.58 [29.26, 49.35] | refuted: -40.52 [-50.03, -30.34] | refuted: -40.65 [-50.33, -30.39] |
| flores32/qwen2.5-7b.cuda.q8_0 | failed | confirmed: R = 0.00 [-0.09, 0.10] | confirmed: R = 89.70 [74.95, 103.63] | refuted: -89.78 [-103.45, -75.36] | refuted: -89.66 [-103.48, -74.92] |
| flores11/bggpt-gemma-2-9b-it-v1.0.cuda.q8_0 | passed | confirmed: R = 0.04 [0.00, 0.07] | inconclusive: R = 0.03 [-0.09, 0.16] | inconclusive: -0.06 [-0.16, 0.04] | inconclusive: -0.07 [-0.18, 0.03] |
| flores11/gemma-2-9b-it.cuda.q8_0 | passed | confirmed: R = -0.00 [-0.04, 0.03] | inconclusive: R = -0.08 [-0.18, 0.03] | inconclusive: 0.06 [-0.03, 0.16] | inconclusive: -0.00 [-0.11, 0.11] |
| flores11/mamaylm-gemma-2-9b-it-v0.1.cuda.q8_0 | passed | confirmed: R = 0.02 [-0.02, 0.05] | confirmed: R = 0.21 [0.09, 0.33] | inconclusive: -0.08 [-0.17, 0.02] | inconclusive: -0.04 [-0.17, 0.09] |

| pair | V2 base / adapted | corpus | verdict | κ base → adapted | manipulation: κ(base) − κ(adapted) | ratio_lt4 base → adapted | Δ ratio_lt4 |
|---|---|---|---|---|---|---|---|
| uk | passed / passed | flores32 | inconclusive | 1.299 → 1.203 | 0.097 [0.082, 0.112] | 2.02 → 1.90 | 0.12 [-8.47, 4.57] |
| bg | passed / passed | flores11 | inconclusive | 1.232 → 1.141 | 0.091 [0.080, 0.102] | 0.19 → 1.29 | -1.10 [-6.25, 1.46] |

Replicate flores32/qwen2.5-1.5b.cpu: stable {'P2': ['confirmed', 'confirmed', True], 'P3': ['refuted', 'refuted', True], 'P4': ['refuted', 'refuted', True]}
