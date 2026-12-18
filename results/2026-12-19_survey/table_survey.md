| model | engine / backend / weights / threads | V2 | corpus (L − EN) | K/V | KV KiB/tok | rel. loss EN, % | rel. loss L, % | R, pp |
|---|---|---|---|---|---|---|---|---|
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 204.0 | 0.04 [-0.02, 0.09] | -0.04 [-0.11, 0.03] | -0.08 [-0.18, 0.03] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 108.0 | 0.04 [-0.20, 0.27] | 0.23 [-0.02, 0.48] | 0.19 [-0.16, 0.55] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/f16 | 246.0 | -0.00 [-0.32, 0.32] | -0.06 [-0.37, 0.23] | -0.06 [-0.48, 0.35] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/q4_0 | 246.0 | 0.03 [-0.06, 0.11] | 0.18 [0.03, 0.31] | 0.15 [-0.03, 0.33] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q8_0 | 156.0 | -0.12 [-0.34, 0.12] | -0.10 [-0.36, 0.16] | 0.02 [-0.32, 0.38] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 156.0 | 0.05 [-0.05, 0.15] | 0.09 [-0.07, 0.26] | 0.04 [-0.13, 0.22] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q5_1/q5_1 | 144.0 | 0.03 [-0.17, 0.19] | 0.24 [0.12, 0.35] | 0.21 [0.01, 0.43] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 204.0 | -0.02 [-0.07, 0.04] | 0.02 [-0.06, 0.09] | 0.03 [-0.07, 0.13] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 108.0 | -0.27 [-0.52, -0.01] | -0.51 [-0.84, -0.18] | -0.24 [-0.67, 0.23] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 246.0 | -0.38 [-0.60, -0.16] | -0.43 [-0.65, -0.21] | -0.05 [-0.38, 0.28] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 246.0 | 0.03 [-0.06, 0.12] | -0.03 [-0.18, 0.13] | -0.06 [-0.23, 0.11] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q8_0 | 156.0 | -0.30 [-0.56, -0.04] | -0.58 [-0.78, -0.35] | -0.28 [-0.64, 0.09] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 156.0 | 0.05 [-0.06, 0.15] | -0.06 [-0.21, 0.09] | -0.11 [-0.32, 0.10] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q5_1/q5_1 | 144.0 | 0.03 [-0.10, 0.16] | 0.08 [-0.07, 0.23] | 0.04 [-0.12, 0.22] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 68.0 | 0.02 [-0.01, 0.06] | 0.03 [-0.01, 0.08] | 0.01 [-0.05, 0.06] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 36.0 | 0.29 [0.16, 0.42] | 0.62 [0.42, 0.82] | 0.33 [0.10, 0.57] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/f16 | 82.0 | 0.20 [0.03, 0.37] | 0.47 [0.29, 0.64] | 0.27 [0.04, 0.47] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/q4_0 | 82.0 | 0.09 [-0.00, 0.19] | 0.10 [0.00, 0.20] | 0.01 [-0.14, 0.17] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q8_0 | 52.0 | 0.17 [0.00, 0.33] | 0.53 [0.37, 0.69] | 0.36 [0.13, 0.59] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 52.0 | 0.10 [0.00, 0.19] | 0.10 [-0.01, 0.20] | 0.00 [-0.13, 0.14] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q5_1/q5_1 | 48.0 | 0.06 [-0.01, 0.12] | 0.09 [-0.01, 0.18] | 0.03 [-0.10, 0.15] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 68.0 | 0.04 [-0.01, 0.11] | -0.03 [-0.06, 0.01] | -0.07 [-0.15, -0.00] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 36.0 | 0.26 [0.04, 0.48] | 0.46 [0.29, 0.63] | 0.20 [-0.06, 0.46] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 82.0 | 0.19 [-0.01, 0.39] | 0.51 [0.36, 0.65] | 0.31 [0.08, 0.54] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 82.0 | 0.15 [0.03, 0.27] | 0.04 [-0.06, 0.14] | -0.11 [-0.23, 0.02] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q8_0 | 52.0 | 0.17 [-0.07, 0.39] | 0.48 [0.32, 0.64] | 0.31 [0.04, 0.57] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 52.0 | 0.12 [0.04, 0.21] | 0.05 [-0.06, 0.15] | -0.07 [-0.20, 0.05] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q5_1/q5_1 | 48.0 | 0.07 [-0.02, 0.17] | 0.06 [-0.03, 0.15] | -0.01 [-0.12, 0.09] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 204.0 | 0.01 [-0.03, 0.04] | -0.02 [-0.06, 0.03] | -0.02 [-0.07, 0.02] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 108.0 | -0.01 [-0.15, 0.13] | 0.20 [-0.02, 0.42] | 0.22 [-0.04, 0.48] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/f16 | 246.0 | 0.02 [-0.13, 0.18] | 0.26 [0.07, 0.43] | 0.23 [-0.01, 0.46] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/q4_0 | 246.0 | 0.01 [-0.06, 0.09] | 0.13 [0.03, 0.22] | 0.11 [-0.01, 0.24] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q8_0 | 156.0 | 0.10 [-0.06, 0.25] | 0.30 [0.14, 0.47] | 0.21 [-0.01, 0.42] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 156.0 | -0.00 [-0.09, 0.09] | 0.11 [-0.02, 0.25] | 0.11 [-0.06, 0.28] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q5_1/q5_1 | 144.0 | -0.02 [-0.11, 0.07] | 0.11 [0.03, 0.19] | 0.13 [0.01, 0.24] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 204.0 | 0.03 [-0.00, 0.06] | -0.00 [-0.05, 0.05] | -0.03 [-0.08, 0.02] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 108.0 | 0.06 [-0.14, 0.26] | 0.45 [0.24, 0.67] | 0.39 [0.14, 0.66] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 246.0 | -0.08 [-0.30, 0.14] | 0.29 [0.07, 0.51] | 0.37 [0.07, 0.69] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 246.0 | 0.04 [-0.03, 0.11] | -0.01 [-0.10, 0.09] | -0.04 [-0.15, 0.06] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q8_0 | 156.0 | -0.04 [-0.27, 0.21] | 0.28 [0.07, 0.50] | 0.32 [0.08, 0.56] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 156.0 | 0.08 [0.01, 0.15] | -0.05 [-0.15, 0.06] | -0.13 [-0.25, -0.01] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q5_1/q5_1 | 144.0 | 0.02 [-0.06, 0.10] | 0.09 [-0.03, 0.21] | 0.07 [-0.08, 0.22] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 68.0 | -0.00 [-0.03, 0.02] | 0.02 [-0.01, 0.05] | 0.02 [-0.02, 0.05] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 36.0 | 0.20 [0.07, 0.34] | 0.35 [0.18, 0.51] | 0.15 [-0.07, 0.36] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/f16 | 82.0 | 0.15 [0.05, 0.26] | 0.29 [0.16, 0.41] | 0.14 [-0.03, 0.31] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/q4_0 | 82.0 | 0.04 [-0.01, 0.09] | -0.03 [-0.10, 0.04] | -0.07 [-0.15, 0.01] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q8_0 | 52.0 | 0.11 [0.00, 0.22] | 0.28 [0.14, 0.40] | 0.17 [-0.00, 0.33] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 52.0 | 0.01 [-0.04, 0.06] | 0.01 [-0.06, 0.07] | -0.00 [-0.08, 0.07] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q5_1/q5_1 | 48.0 | 0.03 [-0.03, 0.09] | 0.09 [0.02, 0.15] | 0.06 [-0.02, 0.13] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 68.0 | -0.01 [-0.04, 0.03] | 0.03 [0.00, 0.06] | 0.04 [-0.01, 0.08] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 36.0 | 0.20 [0.03, 0.37] | 0.25 [0.10, 0.39] | 0.05 [-0.21, 0.30] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 82.0 | 0.09 [-0.03, 0.22] | 0.35 [0.23, 0.48] | 0.26 [0.06, 0.46] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 82.0 | 0.03 [-0.05, 0.11] | 0.01 [-0.07, 0.08] | -0.02 [-0.13, 0.08] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q8_0 | 52.0 | 0.13 [0.01, 0.25] | 0.27 [0.16, 0.38] | 0.14 [-0.04, 0.33] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 52.0 | -0.01 [-0.08, 0.07] | 0.03 [-0.04, 0.09] | 0.04 [-0.07, 0.14] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q5_1/q5_1 | 48.0 | 0.01 [-0.05, 0.08] | 0.05 [-0.02, 0.13] | 0.04 [-0.05, 0.13] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/f16 | 512.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 272.0 | 0.01 [-0.03, 0.05] | -0.02 [-0.05, 0.00] | -0.04 [-0.08, 0.01] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 144.0 | 0.19 [0.04, 0.36] | 0.35 [0.24, 0.46] | 0.16 [-0.02, 0.34] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/f16 | 328.0 | 0.04 [-0.07, 0.15] | 0.10 [-0.00, 0.19] | 0.05 [-0.12, 0.21] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/q4_0 | 328.0 | 0.08 [-0.02, 0.18] | 0.19 [0.12, 0.26] | 0.11 [-0.00, 0.22] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q8_0 | 208.0 | 0.08 [-0.05, 0.21] | 0.20 [0.11, 0.30] | 0.13 [-0.04, 0.29] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 208.0 | 0.01 [-0.10, 0.12] | 0.15 [0.06, 0.23] | 0.14 [-0.00, 0.28] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q5_1/q5_1 | 192.0 | 0.08 [0.01, 0.16] | 0.03 [-0.02, 0.07] | -0.06 [-0.15, 0.04] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 512.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 272.0 | -0.01 [-0.04, 0.02] | -0.01 [-0.04, 0.02] | 0.00 [-0.04, 0.05] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 144.0 | 0.24 [0.05, 0.44] | 0.34 [0.23, 0.45] | 0.10 [-0.12, 0.31] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 328.0 | 0.07 [-0.08, 0.22] | 0.13 [0.03, 0.23] | 0.06 [-0.11, 0.23] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 328.0 | 0.11 [0.02, 0.21] | 0.11 [0.03, 0.20] | 0.00 [-0.10, 0.11] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q8_0 | 208.0 | -0.02 [-0.17, 0.11] | 0.14 [0.06, 0.22] | 0.16 [0.01, 0.33] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 208.0 | 0.19 [0.09, 0.29] | 0.17 [0.10, 0.24] | -0.02 [-0.14, 0.11] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q5_1/q5_1 | 192.0 | -0.03 [-0.10, 0.04] | 0.01 [-0.04, 0.07] | 0.04 [-0.05, 0.13] |
| qwen3-8b-base | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/f16 | 144.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| qwen3-8b-base | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 76.5 | -0.13 [-0.24, -0.00] | -0.22 [-0.39, -0.07] | -0.09 [-0.32, 0.10] |
| qwen3-8b-base | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 40.5 | 1.38 [0.61, 2.22] | 2.45 [1.28, 3.70] | 1.07 [-0.42, 2.63] |
| qwen3-8b-base | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/f16 | 92.2 | 1.25 [0.50, 2.06] | 2.03 [1.06, 3.11] | 0.78 [-0.49, 2.15] |
| qwen3-8b-base | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/q4_0 | 92.2 | 0.22 [0.02, 0.44] | -0.00 [-0.35, 0.32] | -0.22 [-0.66, 0.17] |
| qwen3-8b-base | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q8_0 | 58.5 | 1.56 [0.83, 2.28] | 2.52 [1.58, 3.63] | 0.97 [-0.22, 2.31] |
| qwen3-8b-base | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 58.5 | 0.14 [-0.04, 0.33] | 0.15 [-0.13, 0.42] | 0.01 [-0.30, 0.31] |
| qwen3-8b-base | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q5_1/q5_1 | 54.0 | 0.91 [0.44, 1.39] | 1.04 [0.48, 1.66] | 0.13 [-0.56, 0.83] |
| qwen3-8b-base | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 144.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| qwen3-8b-base | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 76.5 | 0.03 [-0.14, 0.27] | -0.14 [-0.32, 0.02] | -0.17 [-0.48, 0.08] |
| qwen3-8b-base | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 40.5 | 0.05 [-0.66, 0.73] | 1.55 [0.36, 2.84] | 1.50 [0.14, 2.90] |
| qwen3-8b-base | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 92.2 | 0.67 [-0.31, 1.67] | 2.99 [1.76, 4.43] | 2.32 [0.52, 4.21] |
| qwen3-8b-base | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 92.2 | -0.52 [-0.84, -0.19] | -0.47 [-1.05, 0.06] | 0.05 [-0.61, 0.64] |
| qwen3-8b-base | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q8_0 | 58.5 | 0.90 [-0.03, 1.83] | 2.46 [1.19, 3.82] | 1.55 [-0.12, 3.29] |
| qwen3-8b-base | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 58.5 | -0.43 [-0.80, -0.03] | -0.72 [-1.35, -0.13] | -0.29 [-0.98, 0.37] |
| qwen3-8b-base | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q5_1/q5_1 | 54.0 | 0.83 [0.30, 1.41] | 1.24 [0.59, 1.93] | 0.41 [-0.55, 1.33] |

### P12a
| run | K/V | verdict | rel_EN, % [95% CI] |
|---|---|---|---|
| flores32/uk/gemma-3-12b-it.cuda.q8_0 | q4_0_f16 | confirmed | -0.38 [-0.60, -0.16] |
| flores32/uk/gemma-3-12b-it.cuda.q8_0 | q4_0_q4_0 | confirmed | -0.27 [-0.52, -0.01] |
| flores32/uk/mamaylm-gemma-3-12b-it-v1.0.cuda.q8_0 | q4_0_f16 | confirmed | -0.08 [-0.30, 0.14] |
| flores32/uk/mamaylm-gemma-3-12b-it-v1.0.cuda.q8_0 | q4_0_q4_0 | confirmed | 0.06 [-0.14, 0.26] |
| flores32/uk/olmo-2-1124-7b.cuda.q8_0 | q4_0_f16 | confirmed | 0.07 [-0.08, 0.22] |
| flores32/uk/olmo-2-1124-7b.cuda.q8_0 | q4_0_q4_0 | confirmed | 0.24 [0.05, 0.44] |
| flores32/uk/qwen3-8b-base.cuda.q8_0 | q4_0_f16 | confirmed | 0.67 [-0.31, 1.67] |
| flores32/uk/qwen3-8b-base.cuda.q8_0 | q4_0_q4_0 | confirmed | 0.05 [-0.66, 0.73] |

### P12b
| run | K/V | verdict | rel_EN, % [95% CI] |
|---|---|---|---|
| flores32/uk/llama-3.1-8b.cuda.q8_0 | q4_0_f16 | confirmed | 0.19 [-0.01, 0.39] |
| flores32/uk/llama-3.1-8b.cuda.q8_0 | q4_0_q4_0 | confirmed | 0.26 [0.04, 0.48] |
| flores32/uk/mistral-7b-v0.3.cuda.q8_0 | q4_0_f16 | confirmed | 0.09 [-0.03, 0.22] |
| flores32/uk/mistral-7b-v0.3.cuda.q8_0 | q4_0_q4_0 | confirmed | 0.20 [0.03, 0.37] |

### P12c (q8_0/q8_0)
| run | verdict | R, pp [95% CI] |
|---|---|---|
| flores32/uk/gemma-3-12b-it.cuda.q8_0 | confirmed | 0.03 [-0.07, 0.13] |
| flores32/uk/llama-3.1-8b.cuda.q8_0 | confirmed | -0.07 [-0.15, -0.00] |
| flores32/uk/mamaylm-gemma-3-12b-it-v1.0.cuda.q8_0 | confirmed | -0.03 [-0.08, 0.02] |
| flores32/uk/mistral-7b-v0.3.cuda.q8_0 | confirmed | 0.04 [-0.01, 0.08] |
| flores32/uk/olmo-2-1124-7b.cuda.q8_0 | confirmed | 0.00 [-0.04, 0.05] |
| flores32/uk/qwen3-8b-base.cuda.q8_0 | inconclusive | -0.17 [-0.48, 0.08] |

### P12d (rel_EN >= 1%)
| cell | verdict | rel_EN, % | R, pp [95% CI] |
|---|---|---|---|
| flores32/uk/qwen3-8b-base.cuda.q4_k_m:q4_0_q4_0 | inconclusive | 1.38 | 1.07 [-0.42, 2.63] |
| flores32/uk/qwen3-8b-base.cuda.q4_k_m:q4_0_f16 | inconclusive | 1.25 | 0.78 [-0.49, 2.15] |
| flores32/uk/qwen3-8b-base.cuda.q4_k_m:q4_0_q8_0 | inconclusive | 1.56 | 0.97 [-0.22, 2.31] |

### P12e (weights x cache, q4_0/q4_0)
| model.backend | verdict | R(Q8_0) | R(Q4_K_M) | ΔR (Q4_K_M − Q8_0) [95% CI] | I_pp (shared Q8_0 base) |
|---|---|---|---|---|---|
| gemma-3-12b-it.cuda | inconclusive | -0.24 | 0.19 | 0.43 [-0.13, 0.99] | 0.43 [-0.13, 0.99] |
| llama-3.1-8b.cuda | inconclusive | 0.20 | 0.33 | 0.13 [-0.19, 0.45] | 0.14 [-0.18, 0.46] |
| mamaylm-gemma-3-12b-it-v1.0.cuda | inconclusive | 0.39 | 0.22 | -0.17 [-0.54, 0.20] | -0.17 [-0.54, 0.20] |
| mistral-7b-v0.3.cuda | inconclusive | 0.05 | 0.15 | 0.10 [-0.11, 0.33] | 0.10 [-0.11, 0.33] |
| olmo-2-1124-7b.cuda | inconclusive | 0.10 | 0.16 | 0.06 [-0.22, 0.33] | 0.07 [-0.21, 0.33] |
| qwen3-8b-base.cuda | inconclusive | 1.50 | 1.07 | -0.43 [-1.86, 0.98] | -0.39 [-1.83, 1.03] |

### P12f (Spectra TriLM vs FloatLM, q4_0/q4_0)
| pair | verdict | ratio_lt4(TriLM) | ratio_lt4(FloatLM) | Δ ratio_lt4 [95% CI] |
|---|---|---|---|---|
| spectra_1.5b_cuda_q8 | not_evaluated | — | — | — |
| spectra_2.4b_cuda_q8 | not_evaluated | — | — | — |
| spectra_1.5b_cpu_tq2 | not_evaluated | — | — | — |
| spectra_2.4b_cpu_tq2 | not_evaluated | — | — | — |
| spectra_1.5b_cpu_q8 | not_evaluated | — | — | — |
| spectra_2.4b_cpu_q8 | not_evaluated | — | — | — |
