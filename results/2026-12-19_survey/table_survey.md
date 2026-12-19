| model | engine / backend / weights / threads | V2 | corpus (L − EN) | K/V | KV KiB/tok | rel. loss EN, % | rel. loss L, % | R, pp |
|---|---|---|---|---|---|---|---|---|
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 168.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 89.2 | 0.01 [-0.04, 0.05] | 0.01 [-0.02, 0.04] | 0.00 [-0.05, 0.06] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 47.2 | 0.55 [0.28, 0.82] | 0.40 [0.22, 0.58] | -0.15 [-0.45, 0.14] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 107.6 | 0.55 [0.33, 0.77] | 0.41 [0.18, 0.65] | -0.14 [-0.45, 0.19] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 107.6 | 0.06 [-0.05, 0.18] | 0.06 [-0.03, 0.14] | -0.01 [-0.14, 0.13] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | f16/f16 | 168.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 89.2 | 0.02 [-0.01, 0.05] | 0.00 [-0.02, 0.03] | -0.02 [-0.06, 0.02] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 47.2 | 0.05 [-0.11, 0.20] | 0.18 [0.03, 0.32] | 0.13 [-0.05, 0.32] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 68.2 | -0.02 [-0.09, 0.04] | -0.02 [-0.10, 0.06] | 0.00 [-0.07, 0.08] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | f16/f16 | 168.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 89.2 | -0.01 [-0.04, 0.02] | -0.01 [-0.05, 0.03] | 0.00 [-0.05, 0.05] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 47.2 | 0.27 [0.03, 0.48] | 0.25 [0.10, 0.40] | -0.02 [-0.31, 0.30] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 68.2 | 0.04 [-0.08, 0.16] | 0.05 [-0.04, 0.15] | 0.02 [-0.15, 0.17] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/f16 | 168.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 89.2 | 0.01 [-0.03, 0.04] | -0.01 [-0.05, 0.03] | -0.02 [-0.06, 0.03] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 47.2 | 0.35 [0.15, 0.55] | 0.25 [0.11, 0.40] | -0.10 [-0.34, 0.13] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/f16 | 107.6 | 0.17 [0.03, 0.30] | 0.19 [0.05, 0.32] | 0.02 [-0.16, 0.20] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/q4_0 | 107.6 | 0.03 [-0.04, 0.10] | 0.12 [0.05, 0.20] | 0.10 [-0.01, 0.20] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q8_0 | 68.2 | 0.23 [0.10, 0.35] | 0.23 [0.07, 0.40] | 0.01 [-0.20, 0.20] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 68.2 | 0.06 [-0.03, 0.15] | 0.07 [-0.01, 0.15] | 0.01 [-0.11, 0.13] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q5_1/q5_1 | 63.0 | 0.03 [-0.04, 0.10] | 0.04 [-0.03, 0.11] | 0.01 [-0.09, 0.10] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 168.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 89.2 | 0.02 [-0.01, 0.05] | -0.02 [-0.05, 0.01] | -0.04 [-0.08, -0.00] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 47.2 | 0.17 [0.03, 0.31] | 0.22 [0.08, 0.36] | 0.05 [-0.14, 0.24] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 107.6 | 0.12 [-0.01, 0.27] | 0.20 [0.08, 0.33] | 0.08 [-0.10, 0.25] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 107.6 | 0.03 [-0.03, 0.09] | -0.04 [-0.12, 0.03] | -0.07 [-0.17, 0.03] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q8_0 | 68.2 | 0.05 [-0.07, 0.17] | 0.21 [0.12, 0.30] | 0.16 [0.01, 0.31] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 68.2 | 0.07 [-0.01, 0.16] | -0.01 [-0.09, 0.06] | -0.08 [-0.21, 0.03] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q5_1/q5_1 | 63.0 | 0.05 [-0.01, 0.12] | 0.05 [-0.03, 0.12] | -0.00 [-0.11, 0.11] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 204.0 | 0.01 [-0.04, 0.05] | 0.06 [0.00, 0.13] | 0.06 [-0.02, 0.14] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 108.0 | -0.58 [-0.94, -0.20] | -0.36 [-0.63, -0.08] | 0.22 [-0.25, 0.67] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 246.0 | -0.54 [-0.83, -0.24] | -0.40 [-0.74, -0.05] | 0.14 [-0.35, 0.64] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 246.0 | -0.09 [-0.19, 0.01] | 0.07 [-0.07, 0.21] | 0.16 [0.00, 0.31] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 204.0 | -0.02 [-0.05, 0.02] | -0.08 [-0.12, -0.05] | -0.07 [-0.12, -0.01] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 108.0 | -0.53 [-0.78, -0.28] | -0.55 [-0.84, -0.26] | -0.01 [-0.42, 0.42] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 156.0 | -0.03 [-0.16, 0.08] | -0.02 [-0.14, 0.08] | 0.00 [-0.16, 0.18] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 204.0 | 0.00 [-0.05, 0.05] | -0.04 [-0.10, 0.03] | -0.04 [-0.12, 0.05] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 108.0 | 0.00 [-0.21, 0.21] | 0.49 [0.19, 0.78] | 0.49 [0.17, 0.80] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 156.0 | 0.15 [0.03, 0.27] | 0.10 [-0.05, 0.27] | -0.05 [-0.23, 0.13] |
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
| lapa-12b-pt | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 204.0 | -0.01 [-0.03, 0.02] | 0.00 [-0.03, 0.03] | 0.01 [-0.04, 0.05] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 108.0 | 0.38 [0.17, 0.60] | 0.54 [0.40, 0.68] | 0.16 [-0.07, 0.39] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 246.0 | 0.29 [0.09, 0.49] | 0.50 [0.33, 0.66] | 0.21 [-0.03, 0.45] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 246.0 | -0.00 [-0.08, 0.08] | -0.03 [-0.11, 0.06] | -0.02 [-0.15, 0.10] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 204.0 | -0.00 [-0.04, 0.03] | -0.00 [-0.03, 0.02] | -0.00 [-0.04, 0.04] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 108.0 | 0.16 [0.02, 0.32] | 0.24 [0.11, 0.37] | 0.08 [-0.10, 0.25] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 156.0 | 0.07 [-0.01, 0.15] | -0.02 [-0.10, 0.05] | -0.09 [-0.21, 0.02] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 204.0 | -0.02 [-0.05, 0.01] | 0.01 [-0.02, 0.03] | 0.03 [-0.01, 0.07] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 108.0 | 0.25 [0.13, 0.37] | 0.26 [0.13, 0.40] | 0.01 [-0.17, 0.20] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 156.0 | 0.01 [-0.06, 0.08] | 0.02 [-0.05, 0.09] | 0.01 [-0.11, 0.12] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 204.0 | 0.01 [-0.02, 0.04] | -0.03 [-0.06, -0.00] | -0.04 [-0.08, -0.00] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 108.0 | 0.28 [0.08, 0.47] | 0.19 [0.02, 0.38] | -0.08 [-0.35, 0.20] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/f16 | 246.0 | 0.26 [0.11, 0.41] | 0.14 [-0.01, 0.29] | -0.13 [-0.33, 0.10] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/q4_0 | 246.0 | 0.02 [-0.05, 0.08] | 0.01 [-0.04, 0.06] | -0.01 [-0.07, 0.05] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q8_0 | 156.0 | 0.17 [0.03, 0.32] | 0.18 [0.04, 0.32] | 0.01 [-0.22, 0.22] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 156.0 | 0.00 [-0.07, 0.07] | 0.01 [-0.05, 0.07] | 0.00 [-0.08, 0.09] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q5_1/q5_1 | 144.0 | 0.08 [-0.02, 0.18] | 0.03 [-0.04, 0.09] | -0.05 [-0.18, 0.08] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 204.0 | 0.00 [-0.03, 0.03] | 0.01 [-0.00, 0.03] | 0.01 [-0.02, 0.05] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 108.0 | 0.23 [0.11, 0.37] | 0.30 [0.13, 0.47] | 0.07 [-0.10, 0.23] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 246.0 | 0.15 [-0.01, 0.29] | 0.26 [0.11, 0.41] | 0.11 [-0.12, 0.35] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 246.0 | 0.06 [0.01, 0.12] | 0.01 [-0.05, 0.06] | -0.05 [-0.13, 0.02] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q8_0 | 156.0 | 0.16 [0.03, 0.29] | 0.27 [0.11, 0.44] | 0.12 [-0.11, 0.35] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 156.0 | 0.04 [-0.02, 0.09] | 0.03 [-0.03, 0.08] | -0.01 [-0.09, 0.07] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q5_1/q5_1 | 144.0 | 0.09 [0.04, 0.14] | 0.14 [0.07, 0.21] | 0.05 [-0.03, 0.12] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 68.0 | 0.06 [-0.01, 0.16] | -0.04 [-0.07, 0.00] | -0.10 [-0.19, -0.02] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 36.0 | 0.23 [-0.11, 0.54] | 0.90 [0.56, 1.24] | 0.67 [0.25, 1.11] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 82.0 | 0.21 [-0.15, 0.53] | 0.94 [0.63, 1.28] | 0.74 [0.32, 1.17] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 82.0 | 0.09 [-0.08, 0.24] | 0.06 [-0.04, 0.17] | -0.02 [-0.21, 0.17] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 68.0 | -0.01 [-0.04, 0.02] | 0.04 [0.01, 0.07] | 0.05 [-0.00, 0.09] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 36.0 | 0.26 [0.05, 0.47] | 0.41 [0.24, 0.57] | 0.14 [-0.10, 0.37] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 52.0 | 0.15 [0.04, 0.25] | 0.09 [0.01, 0.17] | -0.05 [-0.17, 0.07] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 68.0 | 0.02 [-0.01, 0.05] | 0.01 [-0.03, 0.04] | -0.01 [-0.07, 0.04] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 36.0 | 0.28 [0.03, 0.53] | 0.87 [0.66, 1.07] | 0.59 [0.23, 0.93] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 52.0 | 0.04 [-0.11, 0.16] | 0.14 [0.04, 0.24] | 0.10 [-0.07, 0.28] |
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
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 204.0 | 0.01 [-0.03, 0.05] | 0.00 [-0.05, 0.05] | -0.01 [-0.07, 0.05] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 108.0 | 0.42 [0.18, 0.67] | 0.52 [0.25, 0.78] | 0.09 [-0.29, 0.45] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 246.0 | 0.33 [0.07, 0.57] | 0.34 [0.10, 0.59] | 0.02 [-0.35, 0.38] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 246.0 | -0.05 [-0.15, 0.05] | 0.02 [-0.09, 0.13] | 0.08 [-0.08, 0.23] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 204.0 | 0.00 [-0.03, 0.04] | 0.02 [-0.03, 0.06] | 0.01 [-0.04, 0.07] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 108.0 | -0.03 [-0.26, 0.19] | 0.35 [0.12, 0.60] | 0.38 [0.12, 0.63] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 156.0 | 0.05 [-0.03, 0.13] | -0.08 [-0.15, -0.01] | -0.13 [-0.25, -0.01] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 204.0 | -0.01 [-0.05, 0.03] | 0.01 [-0.03, 0.06] | 0.02 [-0.04, 0.08] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 108.0 | 0.54 [0.34, 0.74] | 0.58 [0.38, 0.78] | 0.05 [-0.26, 0.34] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 156.0 | 0.05 [-0.04, 0.13] | 0.14 [0.06, 0.24] | 0.10 [-0.01, 0.22] |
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
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 68.0 | 0.02 [-0.02, 0.05] | 0.06 [0.03, 0.09] | 0.05 [0.00, 0.09] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 36.0 | 0.27 [0.10, 0.44] | 0.49 [0.29, 0.70] | 0.22 [-0.04, 0.47] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 82.0 | 0.18 [0.03, 0.32] | 0.46 [0.25, 0.67] | 0.29 [-0.00, 0.57] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 82.0 | 0.06 [-0.00, 0.13] | 0.05 [-0.04, 0.15] | -0.01 [-0.13, 0.11] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 68.0 | -0.00 [-0.02, 0.02] | -0.02 [-0.05, 0.01] | -0.01 [-0.05, 0.02] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 36.0 | 0.19 [0.06, 0.31] | 0.21 [0.05, 0.37] | 0.03 [-0.17, 0.23] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 52.0 | 0.05 [-0.03, 0.13] | 0.02 [-0.05, 0.08] | -0.03 [-0.13, 0.07] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 68.0 | -0.01 [-0.03, 0.01] | 0.02 [-0.01, 0.04] | 0.03 [-0.01, 0.07] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 36.0 | 0.19 [0.05, 0.35] | 0.47 [0.28, 0.65] | 0.27 [-0.01, 0.54] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 52.0 | 0.05 [-0.02, 0.12] | 0.15 [0.07, 0.23] | 0.09 [-0.00, 0.19] |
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
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 512.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 272.0 | -0.03 [-0.08, 0.01] | -0.02 [-0.06, 0.02] | 0.01 [-0.05, 0.07] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 144.0 | 0.46 [0.26, 0.67] | 0.57 [0.41, 0.73] | 0.11 [-0.20, 0.41] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 328.0 | 0.09 [-0.11, 0.25] | 0.33 [0.22, 0.44] | 0.24 [0.05, 0.46] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 328.0 | 0.20 [0.08, 0.35] | 0.30 [0.18, 0.41] | 0.09 [-0.10, 0.27] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | f16/f16 | 512.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 272.0 | -0.00 [-0.02, 0.02] | 0.00 [-0.02, 0.02] | 0.00 [-0.02, 0.02] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 144.0 | 0.24 [0.07, 0.43] | 0.37 [0.26, 0.48] | 0.13 [-0.08, 0.31] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 208.0 | 0.13 [0.04, 0.23] | 0.20 [0.12, 0.28] | 0.06 [-0.06, 0.17] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | f16/f16 | 512.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 272.0 | 0.01 [-0.02, 0.04] | -0.00 [-0.04, 0.03] | -0.01 [-0.06, 0.03] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 144.0 | 0.18 [0.04, 0.32] | 0.45 [0.34, 0.56] | 0.28 [0.06, 0.48] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 208.0 | 0.14 [0.07, 0.21] | 0.21 [0.14, 0.28] | 0.08 [-0.02, 0.17] |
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
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 144.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 76.5 | -0.14 [-0.26, -0.01] | 0.00 [-0.08, 0.09] | 0.14 [-0.00, 0.29] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 40.5 | 1.28 [0.65, 1.92] | 2.26 [1.81, 2.72] | 0.98 [0.19, 1.76] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 92.2 | 1.11 [0.57, 1.67] | 1.96 [1.48, 2.45] | 0.85 [0.06, 1.63] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 92.2 | 0.09 [-0.06, 0.24] | 0.20 [0.10, 0.30] | 0.11 [-0.05, 0.27] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | f16/f16 | 144.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 76.5 | 0.01 [-0.04, 0.06] | -0.00 [-0.04, 0.04] | -0.01 [-0.08, 0.06] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 40.5 | 0.59 [0.06, 1.11] | 1.52 [1.12, 1.95] | 0.93 [0.17, 1.74] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 58.5 | -0.02 [-0.14, 0.10] | 0.07 [-0.00, 0.15] | 0.09 [-0.04, 0.22] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | f16/f16 | 144.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 76.5 | -0.05 [-0.11, 0.01] | 0.05 [-0.01, 0.10] | 0.10 [0.03, 0.16] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 40.5 | 2.09 [1.18, 3.11] | 2.48 [1.84, 3.23] | 0.40 [-0.94, 1.71] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 58.5 | -0.02 [-0.18, 0.13] | 0.07 [-0.03, 0.16] | 0.09 [-0.08, 0.28] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/f16 | 144.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 76.5 | -0.02 [-0.11, 0.05] | 0.02 [-0.02, 0.08] | 0.05 [-0.03, 0.13] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 40.5 | 1.13 [0.23, 2.15] | 1.16 [0.74, 1.61] | 0.03 [-1.13, 1.13] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/f16 | 92.2 | 0.83 [0.00, 1.73] | 1.21 [0.78, 1.66] | 0.38 [-0.70, 1.41] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/q4_0 | 92.2 | 0.04 [-0.07, 0.14] | 0.17 [0.10, 0.24] | 0.13 [0.02, 0.24] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q8_0 | 58.5 | 1.04 [0.19, 2.00] | 1.13 [0.71, 1.57] | 0.09 [-0.98, 1.09] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 58.5 | -0.04 [-0.19, 0.11] | 0.14 [0.06, 0.22] | 0.17 [0.01, 0.35] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q5_1/q5_1 | 54.0 | -0.43 [-0.72, -0.19] | 0.06 [-0.09, 0.22] | 0.49 [0.20, 0.83] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 144.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 76.5 | 0.03 [-0.05, 0.14] | -0.02 [-0.06, 0.03] | -0.05 [-0.18, 0.06] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 40.5 | 0.55 [0.04, 1.09] | 1.72 [1.27, 2.17] | 1.17 [0.46, 1.92] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 92.2 | 0.56 [-0.03, 1.21] | 1.56 [1.25, 1.90] | 1.00 [0.25, 1.74] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 92.2 | 0.11 [-0.02, 0.26] | 0.15 [0.07, 0.22] | 0.04 [-0.13, 0.19] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q8_0 | 58.5 | 0.34 [-0.19, 0.87] | 1.56 [1.20, 1.91] | 1.22 [0.52, 1.92] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 58.5 | 0.15 [-0.03, 0.36] | 0.09 [0.02, 0.17] | -0.06 [-0.29, 0.14] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q5_1/q5_1 | 54.0 | -0.14 [-0.43, 0.15] | 0.16 [-0.01, 0.33] | 0.30 [-0.07, 0.65] |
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
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q8_0/q8_0 | 102.0 | 0.00 [-0.03, 0.04] | -0.01 [-0.04, 0.03] | -0.01 [-0.06, 0.04] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q4_0/q4_0 | 54.0 | 0.26 [0.06, 0.46] | 0.83 [0.63, 1.02] | 0.57 [0.30, 0.86] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q4_0/f16 | 123.0 | 0.13 [-0.06, 0.31] | 0.58 [0.40, 0.76] | 0.45 [0.21, 0.70] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | f16/q4_0 | 123.0 | 0.09 [0.02, 0.16] | 0.16 [0.08, 0.24] | 0.07 [-0.06, 0.19] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q4_0/q8_0 | 78.0 | 0.20 [0.03, 0.35] | 0.60 [0.45, 0.76] | 0.41 [0.21, 0.61] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q8_0/q4_0 | 78.0 | 0.08 [0.02, 0.14] | 0.16 [0.08, 0.25] | 0.09 [-0.04, 0.22] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 102.0 | 0.02 [-0.02, 0.06] | -0.01 [-0.05, 0.03] | -0.03 [-0.08, 0.02] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 54.0 | 1.06 [0.84, 1.27] | 1.78 [1.54, 2.04] | 0.73 [0.42, 1.03] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 123.0 | 0.96 [0.70, 1.21] | 1.56 [1.36, 1.78] | 0.61 [0.28, 0.95] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 123.0 | 0.09 [0.01, 0.16] | 0.26 [0.17, 0.34] | 0.17 [0.05, 0.29] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 102.0 | 0.01 [-0.01, 0.03] | 0.01 [-0.02, 0.03] | 0.00 [-0.03, 0.03] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 54.0 | 0.31 [0.13, 0.50] | 0.64 [0.44, 0.84] | 0.32 [0.05, 0.61] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 78.0 | 0.14 [0.07, 0.22] | 0.14 [0.05, 0.23] | -0.01 [-0.10, 0.09] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 102.0 | -0.00 [-0.04, 0.03] | -0.03 [-0.06, 0.01] | -0.03 [-0.08, 0.03] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 54.0 | 0.52 [0.37, 0.68] | 1.25 [1.07, 1.45] | 0.73 [0.50, 0.97] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 78.0 | 0.04 [-0.05, 0.13] | 0.40 [0.30, 0.49] | 0.36 [0.23, 0.48] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 102.0 | -0.02 [-0.05, 0.02] | -0.01 [-0.06, 0.03] | 0.00 [-0.07, 0.06] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 54.0 | 0.38 [0.20, 0.56] | 0.95 [0.75, 1.16] | 0.58 [0.29, 0.86] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/f16 | 123.0 | 0.38 [0.24, 0.54] | 0.67 [0.53, 0.83] | 0.29 [0.05, 0.52] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/q4_0 | 123.0 | 0.14 [0.07, 0.22] | 0.24 [0.14, 0.35] | 0.10 [-0.03, 0.24] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q8_0 | 78.0 | 0.32 [0.17, 0.47] | 0.76 [0.61, 0.92] | 0.44 [0.22, 0.66] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 78.0 | 0.11 [0.03, 0.19] | 0.23 [0.13, 0.33] | 0.12 [-0.00, 0.24] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q5_1/q5_1 | 72.0 | 0.02 [-0.06, 0.10] | 0.16 [0.06, 0.25] | 0.14 [0.02, 0.26] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 102.0 | 0.01 [-0.02, 0.04] | -0.00 [-0.03, 0.02] | -0.01 [-0.05, 0.03] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 54.0 | 0.29 [0.12, 0.46] | 0.79 [0.59, 0.98] | 0.50 [0.29, 0.72] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 123.0 | 0.19 [0.00, 0.37] | 0.67 [0.52, 0.83] | 0.48 [0.25, 0.72] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 123.0 | 0.11 [0.04, 0.17] | 0.11 [0.01, 0.22] | 0.01 [-0.12, 0.14] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q8_0 | 78.0 | 0.20 [0.00, 0.40] | 0.62 [0.46, 0.80] | 0.42 [0.20, 0.65] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 78.0 | 0.10 [0.03, 0.16] | 0.08 [-0.03, 0.18] | -0.02 [-0.17, 0.12] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q5_1/q5_1 | 72.0 | 0.04 [-0.03, 0.12] | 0.09 [0.01, 0.17] | 0.05 [-0.07, 0.17] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q8_0/q8_0 | 143.4 | -0.00 [-0.03, 0.03] | -0.00 [-0.04, 0.03] | -0.00 [-0.05, 0.05] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q4_0/q4_0 | 75.9 | 0.24 [0.08, 0.40] | 0.67 [0.48, 0.85] | 0.43 [0.21, 0.64] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q4_0/f16 | 173.0 | 0.12 [-0.01, 0.25] | 0.48 [0.34, 0.63] | 0.36 [0.18, 0.54] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | f16/q4_0 | 173.0 | 0.06 [0.01, 0.12] | 0.10 [0.01, 0.19] | 0.04 [-0.07, 0.14] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q4_0/q8_0 | 109.7 | 0.10 [-0.05, 0.24] | 0.49 [0.34, 0.64] | 0.39 [0.20, 0.59] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q8_0/q4_0 | 109.7 | 0.02 [-0.05, 0.09] | 0.11 [0.03, 0.20] | 0.09 [-0.02, 0.21] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 143.4 | 0.02 [-0.01, 0.06] | 0.01 [-0.03, 0.05] | -0.01 [-0.06, 0.04] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 75.9 | 0.69 [0.50, 0.88] | 1.27 [1.02, 1.50] | 0.57 [0.26, 0.90] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 173.0 | 0.74 [0.49, 1.00] | 1.06 [0.86, 1.27] | 0.33 [-0.04, 0.69] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 173.0 | 0.10 [0.03, 0.16] | 0.20 [0.11, 0.30] | 0.11 [0.01, 0.20] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 143.4 | 0.01 [-0.02, 0.03] | -0.00 [-0.03, 0.02] | -0.01 [-0.05, 0.03] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 75.9 | 0.30 [0.17, 0.43] | 0.65 [0.48, 0.82] | 0.35 [0.13, 0.57] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 109.7 | 0.06 [-0.00, 0.13] | 0.11 [0.02, 0.19] | 0.04 [-0.05, 0.13] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 143.4 | 0.00 [-0.03, 0.04] | 0.00 [-0.03, 0.04] | -0.00 [-0.05, 0.05] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 75.9 | 0.34 [0.23, 0.46] | 0.82 [0.66, 0.99] | 0.48 [0.29, 0.67] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 109.7 | -0.01 [-0.08, 0.07] | 0.14 [0.06, 0.22] | 0.14 [0.03, 0.25] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 143.4 | -0.03 [-0.06, 0.01] | 0.01 [-0.03, 0.05] | 0.04 [-0.01, 0.08] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 75.9 | 0.26 [0.09, 0.41] | 0.70 [0.51, 0.89] | 0.45 [0.22, 0.67] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/f16 | 173.0 | 0.25 [0.09, 0.40] | 0.54 [0.35, 0.72] | 0.29 [0.06, 0.52] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/q4_0 | 173.0 | 0.06 [-0.01, 0.13] | 0.21 [0.10, 0.32] | 0.15 [0.02, 0.28] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q8_0 | 109.7 | 0.25 [0.11, 0.41] | 0.55 [0.37, 0.73] | 0.30 [0.06, 0.54] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 109.7 | 0.08 [0.02, 0.14] | 0.24 [0.14, 0.34] | 0.16 [0.04, 0.28] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q5_1/q5_1 | 101.2 | 0.03 [-0.04, 0.10] | 0.20 [0.13, 0.28] | 0.17 [0.07, 0.27] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 143.4 | 0.03 [0.01, 0.06] | 0.01 [-0.03, 0.06] | -0.02 [-0.08, 0.03] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 75.9 | 0.18 [0.05, 0.31] | 0.57 [0.41, 0.74] | 0.39 [0.21, 0.57] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 173.0 | 0.15 [0.02, 0.28] | 0.52 [0.36, 0.68] | 0.37 [0.18, 0.56] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 173.0 | 0.05 [-0.03, 0.13] | 0.13 [0.05, 0.21] | 0.08 [-0.03, 0.19] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q8_0 | 109.7 | 0.12 [-0.01, 0.26] | 0.47 [0.33, 0.62] | 0.35 [0.17, 0.54] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 109.7 | 0.07 [-0.02, 0.15] | 0.10 [0.03, 0.17] | 0.03 [-0.08, 0.14] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q5_1/q5_1 | 101.2 | 0.05 [-0.03, 0.14] | 0.14 [0.06, 0.23] | 0.09 [-0.03, 0.20] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q8_0/q8_0 | 102.0 | 0.01 [-0.00, 0.03] | 0.01 [-0.01, 0.02] | -0.01 [-0.03, 0.01] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q4_0/q4_0 | 54.0 | 0.11 [0.01, 0.21] | 0.11 [0.02, 0.20] | -0.00 [-0.16, 0.16] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q4_0/f16 | 123.0 | 0.06 [-0.03, 0.14] | 0.13 [0.04, 0.21] | 0.07 [-0.07, 0.21] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | f16/q4_0 | 123.0 | 0.07 [0.03, 0.12] | 0.04 [-0.02, 0.10] | -0.04 [-0.10, 0.03] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q4_0/q8_0 | 78.0 | 0.05 [-0.02, 0.12] | 0.13 [0.05, 0.20] | 0.08 [-0.03, 0.19] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q8_0/q4_0 | 78.0 | 0.05 [0.01, 0.09] | 0.06 [0.01, 0.11] | 0.01 [-0.06, 0.08] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / tq2_0 / 4 | passed | flores32 (UK) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / tq2_0 / 4 | passed | flores32 (UK) | q8_0/q8_0 | 102.0 | -0.03 [-0.08, 0.01] | 0.01 [-0.03, 0.06] | 0.05 [-0.03, 0.12] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / tq2_0 / 4 | passed | flores32 (UK) | q4_0/q4_0 | 54.0 | 0.14 [0.02, 0.25] | 0.21 [0.08, 0.34] | 0.07 [-0.12, 0.27] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / tq2_0 / 4 | passed | flores32 (UK) | q4_0/f16 | 123.0 | 0.07 [-0.03, 0.16] | 0.15 [0.05, 0.25] | 0.08 [-0.08, 0.24] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / tq2_0 / 4 | passed | flores32 (UK) | f16/q4_0 | 123.0 | 0.06 [-0.01, 0.13] | 0.14 [0.06, 0.22] | 0.08 [-0.02, 0.19] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / tq2_0 / 4 | passed | flores32 (UK) | q4_0/q8_0 | 78.0 | 0.04 [-0.05, 0.13] | 0.17 [0.07, 0.27] | 0.13 [-0.02, 0.29] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cpu-avx2-kaggle / tq2_0 / 4 | passed | flores32 (UK) | q8_0/q4_0 | 78.0 | 0.03 [-0.04, 0.11] | 0.06 [-0.01, 0.15] | 0.03 [-0.07, 0.14] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 102.0 | -0.00 [-0.02, 0.02] | 0.02 [-0.00, 0.04] | 0.02 [-0.01, 0.05] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 54.0 | 0.17 [0.09, 0.25] | 0.29 [0.20, 0.37] | 0.12 [0.01, 0.23] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 123.0 | 0.01 [-0.05, 0.08] | 0.17 [0.10, 0.25] | 0.16 [0.05, 0.27] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 123.0 | 0.07 [0.03, 0.10] | 0.07 [0.02, 0.12] | 0.00 [-0.06, 0.07] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 102.0 | 0.01 [-0.01, 0.02] | -0.01 [-0.02, 0.01] | -0.01 [-0.03, 0.01] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 54.0 | 0.12 [0.04, 0.21] | 0.11 [0.01, 0.20] | -0.01 [-0.15, 0.12] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 78.0 | 0.05 [0.01, 0.10] | 0.01 [-0.04, 0.06] | -0.04 [-0.11, 0.02] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 102.0 | -0.02 [-0.04, 0.00] | -0.01 [-0.03, 0.01] | 0.01 [-0.02, 0.05] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 54.0 | 0.05 [-0.04, 0.14] | 0.07 [-0.04, 0.18] | 0.02 [-0.13, 0.17] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 78.0 | 0.03 [-0.02, 0.08] | -0.01 [-0.06, 0.05] | -0.04 [-0.11, 0.04] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 102.0 | 0.00 [-0.02, 0.03] | 0.02 [0.00, 0.04] | 0.01 [-0.02, 0.04] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 54.0 | 0.10 [0.03, 0.17] | 0.13 [0.04, 0.23] | 0.03 [-0.10, 0.16] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/f16 | 123.0 | 0.09 [0.01, 0.16] | 0.13 [0.04, 0.22] | 0.05 [-0.07, 0.17] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/q4_0 | 123.0 | 0.05 [-0.00, 0.10] | 0.05 [0.00, 0.11] | 0.01 [-0.07, 0.09] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q8_0 | 78.0 | 0.05 [-0.01, 0.12] | 0.12 [0.04, 0.20] | 0.07 [-0.05, 0.18] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 78.0 | 0.03 [-0.02, 0.08] | 0.02 [-0.04, 0.08] | -0.01 [-0.10, 0.08] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q5_1/q5_1 | 72.0 | 0.03 [-0.01, 0.08] | 0.08 [0.03, 0.12] | 0.05 [-0.03, 0.11] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 102.0 | 0.01 [-0.01, 0.03] | 0.04 [0.02, 0.06] | 0.03 [-0.00, 0.06] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 54.0 | 0.11 [0.03, 0.19] | 0.19 [0.08, 0.29] | 0.08 [-0.06, 0.21] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 123.0 | 0.06 [-0.01, 0.13] | 0.07 [-0.01, 0.14] | 0.01 [-0.12, 0.13] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 123.0 | 0.06 [0.02, 0.10] | 0.07 [0.02, 0.12] | 0.01 [-0.05, 0.07] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q8_0 | 78.0 | 0.05 [-0.01, 0.11] | 0.12 [0.04, 0.20] | 0.07 [-0.04, 0.18] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 78.0 | 0.06 [0.02, 0.10] | 0.09 [0.02, 0.15] | 0.03 [-0.05, 0.10] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q5_1/q5_1 | 72.0 | 0.01 [-0.03, 0.05] | 0.07 [0.02, 0.11] | 0.05 [0.00, 0.10] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q8_0/q8_0 | 143.4 | 0.01 [-0.01, 0.03] | -0.00 [-0.02, 0.01] | -0.02 [-0.04, 0.01] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q4_0/q4_0 | 75.9 | 0.11 [0.03, 0.20] | 0.13 [0.05, 0.20] | 0.01 [-0.11, 0.14] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q4_0/f16 | 173.0 | 0.05 [-0.03, 0.12] | 0.13 [0.06, 0.19] | 0.08 [-0.03, 0.19] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | f16/q4_0 | 173.0 | 0.05 [0.01, 0.09] | 0.05 [0.01, 0.10] | -0.00 [-0.06, 0.06] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q4_0/q8_0 | 109.7 | 0.08 [-0.01, 0.16] | 0.10 [0.03, 0.17] | 0.02 [-0.09, 0.13] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / q8_0 / 4 | passed | flores32 (UK) | q8_0/q4_0 | 109.7 | 0.04 [0.00, 0.08] | 0.06 [0.01, 0.10] | 0.01 [-0.04, 0.07] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / tq2_0 / 4 | passed | flores32 (UK) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / tq2_0 / 4 | passed | flores32 (UK) | q8_0/q8_0 | 143.4 | -0.01 [-0.06, 0.04] | 0.00 [-0.04, 0.05] | 0.01 [-0.05, 0.08] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / tq2_0 / 4 | passed | flores32 (UK) | q4_0/q4_0 | 75.9 | 0.04 [-0.05, 0.14] | 0.12 [0.05, 0.20] | 0.08 [-0.04, 0.19] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / tq2_0 / 4 | passed | flores32 (UK) | q4_0/f16 | 173.0 | -0.01 [-0.09, 0.06] | 0.13 [0.05, 0.20] | 0.14 [0.02, 0.27] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / tq2_0 / 4 | passed | flores32 (UK) | f16/q4_0 | 173.0 | -0.04 [-0.10, 0.02] | 0.01 [-0.05, 0.06] | 0.04 [-0.04, 0.13] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / tq2_0 / 4 | passed | flores32 (UK) | q4_0/q8_0 | 109.7 | 0.05 [-0.04, 0.12] | 0.06 [-0.01, 0.13] | 0.02 [-0.10, 0.14] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cpu-avx2-kaggle / tq2_0 / 4 | passed | flores32 (UK) | q8_0/q4_0 | 109.7 | -0.00 [-0.06, 0.05] | 0.04 [-0.03, 0.10] | 0.04 [-0.04, 0.12] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 143.4 | 0.00 [-0.02, 0.02] | 0.02 [-0.00, 0.04] | 0.01 [-0.01, 0.04] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 75.9 | 0.11 [0.03, 0.19] | 0.17 [0.09, 0.25] | 0.06 [-0.07, 0.18] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 173.0 | 0.08 [0.01, 0.14] | 0.14 [0.06, 0.22] | 0.06 [-0.06, 0.18] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda-norot / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 173.0 | 0.02 [-0.04, 0.08] | 0.09 [0.03, 0.15] | 0.07 [-0.02, 0.16] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 143.4 | 0.00 [-0.01, 0.02] | 0.01 [-0.01, 0.02] | 0.00 [-0.02, 0.03] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 75.9 | 0.08 [0.01, 0.16] | 0.18 [0.10, 0.26] | 0.10 [-0.01, 0.21] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / f16 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 109.7 | 0.01 [-0.03, 0.05] | 0.08 [0.02, 0.13] | 0.07 [0.00, 0.13] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 143.4 | 0.01 [-0.02, 0.03] | 0.01 [-0.01, 0.02] | 0.00 [-0.03, 0.03] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 75.9 | 0.06 [-0.00, 0.13] | 0.14 [0.06, 0.23] | 0.08 [-0.04, 0.20] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q3_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 109.7 | -0.00 [-0.04, 0.04] | 0.02 [-0.03, 0.08] | 0.03 [-0.04, 0.09] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q8_0 | 143.4 | 0.01 [-0.01, 0.02] | 0.01 [-0.01, 0.03] | 0.00 [-0.03, 0.03] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q4_0 | 75.9 | 0.05 [-0.02, 0.12] | 0.14 [0.05, 0.24] | 0.09 [-0.01, 0.20] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/f16 | 173.0 | 0.07 [0.01, 0.12] | 0.12 [0.06, 0.17] | 0.05 [-0.03, 0.13] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | f16/q4_0 | 173.0 | 0.02 [-0.02, 0.06] | 0.09 [0.04, 0.14] | 0.07 [-0.00, 0.14] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q4_0/q8_0 | 109.7 | 0.06 [0.00, 0.12] | 0.11 [0.03, 0.19] | 0.05 [-0.06, 0.15] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q8_0/q4_0 | 109.7 | 0.02 [-0.02, 0.06] | 0.07 [0.02, 0.12] | 0.05 [-0.01, 0.12] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q4_k_m / 2 | passed | flores32 (UK) | q5_1/q5_1 | 101.2 | 0.03 [-0.02, 0.07] | 0.02 [-0.03, 0.07] | -0.01 [-0.07, 0.05] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q8_0 | 143.4 | -0.01 [-0.02, 0.01] | 0.01 [-0.02, 0.04] | 0.02 [-0.02, 0.05] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q4_0 | 75.9 | 0.07 [-0.02, 0.15] | 0.16 [0.08, 0.24] | 0.09 [-0.04, 0.22] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/f16 | 173.0 | 0.08 [0.01, 0.14] | 0.11 [0.04, 0.18] | 0.04 [-0.07, 0.14] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | f16/q4_0 | 173.0 | 0.03 [-0.01, 0.07] | 0.08 [0.04, 0.13] | 0.06 [0.00, 0.11] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q4_0/q8_0 | 109.7 | 0.02 [-0.06, 0.09] | 0.11 [0.03, 0.19] | 0.10 [-0.02, 0.22] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q8_0/q4_0 | 109.7 | 0.00 [-0.05, 0.05] | 0.08 [0.02, 0.13] | 0.08 [0.00, 0.15] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores32 (UK) | q5_1/q5_1 | 101.2 | -0.01 [-0.05, 0.02] | 0.04 [-0.00, 0.07] | 0.05 [0.00, 0.09] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | f16/f16 | 168.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q8_0 | 89.2 | 0.02 [-0.01, 0.06] | 0.01 [-0.02, 0.04] | -0.01 [-0.06, 0.03] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q4_0/q4_0 | 47.2 | 0.21 [0.07, 0.37] | 0.09 [-0.01, 0.20] | -0.12 [-0.31, 0.06] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q4_0 | 68.2 | -0.02 [-0.07, 0.04] | 0.07 [0.02, 0.12] | 0.09 [0.02, 0.16] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | f16/f16 | 168.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q8_0 | 89.2 | 0.02 [-0.01, 0.06] | 0.01 [-0.02, 0.05] | -0.01 [-0.06, 0.04] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/q4_0 | 47.2 | 0.21 [0.07, 0.37] | 0.17 [0.06, 0.28] | -0.04 [-0.22, 0.13] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q4_0 | 68.2 | -0.02 [-0.07, 0.04] | 0.08 [0.01, 0.15] | 0.09 [0.00, 0.18] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | f16/f16 | 168.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q8_0 | 89.2 | 0.02 [-0.01, 0.06] | 0.00 [-0.02, 0.03] | -0.02 [-0.06, 0.02] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q4_0/q4_0 | 47.2 | 0.21 [0.07, 0.37] | 0.22 [0.12, 0.32] | 0.01 [-0.17, 0.18] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q4_0 | 68.2 | -0.02 [-0.07, 0.04] | -0.00 [-0.06, 0.05] | 0.01 [-0.07, 0.09] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | f16/f16 | 168.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q8_0 | 89.2 | 0.02 [-0.01, 0.06] | 0.03 [0.00, 0.05] | 0.00 [-0.04, 0.05] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q4_0/q4_0 | 47.2 | 0.21 [0.07, 0.37] | 0.14 [0.04, 0.25] | -0.07 [-0.23, 0.08] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q4_0 | 68.2 | -0.02 [-0.07, 0.04] | 0.03 [-0.02, 0.07] | 0.04 [-0.04, 0.12] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | f16/f16 | 168.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q8_0 | 89.2 | 0.02 [-0.01, 0.06] | 0.02 [-0.01, 0.05] | -0.00 [-0.05, 0.04] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q4_0/q4_0 | 47.2 | 0.21 [0.07, 0.37] | 0.18 [0.09, 0.27] | -0.03 [-0.22, 0.14] |
| eurollm-9b-instruct | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q4_0 | 68.2 | -0.02 [-0.07, 0.04] | -0.03 [-0.08, 0.02] | -0.01 [-0.09, 0.06] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q8_0 | 204.0 | -0.00 [-0.04, 0.03] | -0.00 [-0.04, 0.04] | 0.00 [-0.05, 0.06] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q4_0/q4_0 | 108.0 | -0.11 [-0.32, 0.08] | -0.45 [-0.66, -0.23] | -0.33 [-0.58, -0.09] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q4_0 | 156.0 | 0.07 [0.01, 0.14] | 0.00 [-0.09, 0.09] | -0.07 [-0.19, 0.04] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q8_0 | 204.0 | -0.00 [-0.04, 0.03] | -0.00 [-0.04, 0.04] | 0.00 [-0.06, 0.06] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/q4_0 | 108.0 | -0.11 [-0.32, 0.08] | -0.33 [-0.53, -0.13] | -0.21 [-0.50, 0.07] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q4_0 | 156.0 | 0.07 [0.01, 0.14] | 0.01 [-0.07, 0.08] | -0.07 [-0.18, 0.04] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q8_0 | 204.0 | -0.00 [-0.04, 0.03] | 0.01 [-0.04, 0.05] | 0.01 [-0.04, 0.06] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q4_0/q4_0 | 108.0 | -0.11 [-0.32, 0.08] | -0.55 [-0.76, -0.33] | -0.43 [-0.71, -0.16] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q4_0 | 156.0 | 0.07 [0.01, 0.14] | 0.07 [-0.04, 0.17] | -0.01 [-0.12, 0.10] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q8_0 | 204.0 | -0.00 [-0.04, 0.03] | 0.02 [-0.03, 0.06] | 0.02 [-0.03, 0.07] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q4_0/q4_0 | 108.0 | -0.11 [-0.32, 0.08] | -0.38 [-0.59, -0.18] | -0.27 [-0.54, 0.01] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q4_0 | 156.0 | 0.07 [0.01, 0.14] | -0.00 [-0.10, 0.10] | -0.07 [-0.20, 0.05] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q8_0 | 204.0 | -0.00 [-0.04, 0.03] | 0.03 [-0.02, 0.07] | 0.03 [-0.03, 0.09] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q4_0/q4_0 | 108.0 | -0.11 [-0.32, 0.08] | -0.54 [-0.78, -0.31] | -0.42 [-0.72, -0.15] |
| gemma-3-12b-it | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q4_0 | 156.0 | 0.07 [0.01, 0.14] | -0.05 [-0.15, 0.05] | -0.12 [-0.24, 0.00] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q8_0 | 204.0 | -0.01 [-0.03, 0.01] | 0.01 [-0.01, 0.03] | 0.02 [-0.00, 0.05] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q4_0/q4_0 | 108.0 | 0.27 [0.18, 0.37] | 0.22 [0.12, 0.31] | -0.06 [-0.19, 0.08] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q4_0 | 156.0 | 0.10 [0.06, 0.14] | 0.05 [0.01, 0.09] | -0.05 [-0.11, 0.02] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q8_0 | 204.0 | -0.01 [-0.03, 0.01] | -0.01 [-0.03, 0.02] | 0.01 [-0.02, 0.04] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/q4_0 | 108.0 | 0.27 [0.18, 0.37] | 0.50 [0.39, 0.63] | 0.23 [0.09, 0.38] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q4_0 | 156.0 | 0.10 [0.06, 0.14] | 0.04 [-0.01, 0.08] | -0.06 [-0.12, -0.00] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q8_0 | 204.0 | -0.01 [-0.03, 0.01] | 0.03 [0.01, 0.05] | 0.04 [0.01, 0.07] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q4_0/q4_0 | 108.0 | 0.27 [0.18, 0.37] | 0.34 [0.22, 0.47] | 0.07 [-0.08, 0.21] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q4_0 | 156.0 | 0.10 [0.06, 0.14] | 0.05 [-0.00, 0.10] | -0.05 [-0.11, 0.01] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q8_0 | 204.0 | -0.01 [-0.03, 0.01] | 0.00 [-0.02, 0.03] | 0.02 [-0.02, 0.05] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q4_0/q4_0 | 108.0 | 0.27 [0.18, 0.37] | 0.48 [0.36, 0.60] | 0.20 [0.05, 0.36] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q4_0 | 156.0 | 0.10 [0.06, 0.14] | 0.09 [0.04, 0.14] | -0.01 [-0.07, 0.05] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q8_0 | 204.0 | -0.01 [-0.03, 0.01] | -0.01 [-0.03, 0.02] | 0.01 [-0.03, 0.04] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q4_0/q4_0 | 108.0 | 0.27 [0.18, 0.37] | 0.36 [0.24, 0.49] | 0.09 [-0.05, 0.22] |
| lapa-12b-pt | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q4_0 | 156.0 | 0.10 [0.06, 0.14] | 0.05 [-0.01, 0.09] | -0.05 [-0.12, 0.01] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q8_0 | 68.0 | 0.01 [-0.02, 0.04] | -0.02 [-0.05, 0.01] | -0.03 [-0.07, 0.01] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q4_0/q4_0 | 36.0 | 0.42 [0.28, 0.55] | 0.55 [0.40, 0.70] | 0.13 [-0.09, 0.36] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q4_0 | 52.0 | 0.11 [0.05, 0.18] | 0.08 [0.01, 0.16] | -0.03 [-0.12, 0.06] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q8_0 | 68.0 | 0.01 [-0.02, 0.04] | 0.01 [-0.03, 0.04] | -0.01 [-0.05, 0.04] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/q4_0 | 36.0 | 0.42 [0.28, 0.55] | 0.55 [0.41, 0.70] | 0.13 [-0.07, 0.34] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q4_0 | 52.0 | 0.11 [0.05, 0.18] | 0.13 [0.06, 0.20] | 0.02 [-0.07, 0.11] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q8_0 | 68.0 | 0.01 [-0.02, 0.04] | 0.01 [-0.03, 0.04] | -0.01 [-0.05, 0.04] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q4_0/q4_0 | 36.0 | 0.42 [0.28, 0.55] | 0.67 [0.52, 0.82] | 0.25 [0.06, 0.44] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q4_0 | 52.0 | 0.11 [0.05, 0.18] | 0.14 [0.07, 0.22] | 0.03 [-0.07, 0.13] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q8_0 | 68.0 | 0.01 [-0.02, 0.04] | -0.00 [-0.03, 0.03] | -0.01 [-0.06, 0.03] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q4_0/q4_0 | 36.0 | 0.42 [0.28, 0.55] | 0.50 [0.32, 0.69] | 0.08 [-0.16, 0.33] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q4_0 | 52.0 | 0.11 [0.05, 0.18] | 0.10 [0.02, 0.17] | -0.01 [-0.10, 0.08] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q8_0 | 68.0 | 0.01 [-0.02, 0.04] | -0.03 [-0.05, -0.00] | -0.04 [-0.08, -0.00] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q4_0/q4_0 | 36.0 | 0.42 [0.28, 0.55] | 0.38 [0.21, 0.53] | -0.04 [-0.27, 0.19] |
| llama-3.1-8b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q4_0 | 52.0 | 0.11 [0.05, 0.18] | 0.05 [-0.03, 0.12] | -0.06 [-0.16, 0.03] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q8_0 | 204.0 | 0.00 [-0.02, 0.03] | 0.00 [-0.03, 0.03] | -0.00 [-0.04, 0.04] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q4_0/q4_0 | 108.0 | 0.28 [0.17, 0.38] | 0.29 [0.15, 0.45] | 0.02 [-0.17, 0.20] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q4_0 | 156.0 | 0.02 [-0.03, 0.08] | 0.03 [-0.04, 0.10] | 0.01 [-0.07, 0.08] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q8_0 | 204.0 | 0.00 [-0.02, 0.03] | 0.01 [-0.02, 0.04] | 0.01 [-0.03, 0.04] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/q4_0 | 108.0 | 0.28 [0.17, 0.38] | 0.33 [0.17, 0.49] | 0.05 [-0.15, 0.26] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q4_0 | 156.0 | 0.02 [-0.03, 0.08] | 0.05 [-0.02, 0.13] | 0.03 [-0.06, 0.12] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q8_0 | 204.0 | 0.00 [-0.02, 0.03] | 0.00 [-0.03, 0.03] | 0.00 [-0.04, 0.04] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q4_0/q4_0 | 108.0 | 0.28 [0.17, 0.38] | 0.31 [0.14, 0.49] | 0.03 [-0.16, 0.22] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q4_0 | 156.0 | 0.02 [-0.03, 0.08] | 0.04 [-0.03, 0.10] | 0.01 [-0.08, 0.10] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q8_0 | 204.0 | 0.00 [-0.02, 0.03] | -0.00 [-0.03, 0.03] | -0.00 [-0.05, 0.04] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q4_0/q4_0 | 108.0 | 0.28 [0.17, 0.38] | 0.42 [0.25, 0.57] | 0.14 [-0.05, 0.32] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q4_0 | 156.0 | 0.02 [-0.03, 0.08] | 0.05 [-0.02, 0.11] | 0.02 [-0.06, 0.11] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | f16/f16 | 384.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q8_0 | 204.0 | 0.00 [-0.02, 0.03] | -0.03 [-0.06, -0.00] | -0.04 [-0.08, 0.00] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q4_0/q4_0 | 108.0 | 0.28 [0.17, 0.38] | 0.39 [0.24, 0.54] | 0.11 [-0.07, 0.29] |
| mamaylm-gemma-3-12b-it-v1.0 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q4_0 | 156.0 | 0.02 [-0.03, 0.08] | 0.09 [0.05, 0.14] | 0.07 [-0.01, 0.15] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q8_0 | 68.0 | 0.01 [-0.01, 0.03] | 0.01 [-0.01, 0.03] | -0.00 [-0.03, 0.03] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q4_0/q4_0 | 36.0 | 0.11 [0.03, 0.19] | 0.28 [0.18, 0.38] | 0.17 [0.05, 0.29] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q4_0 | 52.0 | -0.01 [-0.06, 0.03] | -0.00 [-0.05, 0.05] | 0.01 [-0.05, 0.07] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q8_0 | 68.0 | 0.01 [-0.01, 0.03] | 0.00 [-0.02, 0.03] | -0.00 [-0.04, 0.03] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/q4_0 | 36.0 | 0.11 [0.03, 0.19] | 0.26 [0.15, 0.38] | 0.16 [0.03, 0.28] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q4_0 | 52.0 | -0.01 [-0.06, 0.03] | 0.01 [-0.04, 0.06] | 0.02 [-0.05, 0.09] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q8_0 | 68.0 | 0.01 [-0.01, 0.03] | -0.00 [-0.02, 0.02] | -0.01 [-0.04, 0.02] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q4_0/q4_0 | 36.0 | 0.11 [0.03, 0.19] | 0.33 [0.21, 0.46] | 0.23 [0.07, 0.39] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q4_0 | 52.0 | -0.01 [-0.06, 0.03] | 0.06 [0.01, 0.12] | 0.07 [-0.00, 0.16] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q8_0 | 68.0 | 0.01 [-0.01, 0.03] | -0.00 [-0.03, 0.02] | -0.01 [-0.04, 0.02] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q4_0/q4_0 | 36.0 | 0.11 [0.03, 0.19] | 0.28 [0.16, 0.40] | 0.17 [0.04, 0.31] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q4_0 | 52.0 | -0.01 [-0.06, 0.03] | 0.06 [0.01, 0.12] | 0.07 [0.00, 0.15] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | f16/f16 | 128.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q8_0 | 68.0 | 0.01 [-0.01, 0.03] | 0.01 [-0.01, 0.03] | -0.00 [-0.03, 0.02] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q4_0/q4_0 | 36.0 | 0.11 [0.03, 0.19] | 0.34 [0.22, 0.46] | 0.24 [0.10, 0.37] |
| mistral-7b-v0.3 | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q4_0 | 52.0 | -0.01 [-0.06, 0.03] | 0.05 [-0.00, 0.09] | 0.06 [-0.01, 0.12] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | f16/f16 | 512.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q8_0 | 272.0 | 0.01 [-0.04, 0.04] | -0.01 [-0.03, 0.01] | -0.02 [-0.06, 0.04] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q4_0/q4_0 | 144.0 | 0.26 [0.16, 0.38] | 0.32 [0.22, 0.42] | 0.06 [-0.08, 0.20] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q4_0 | 208.0 | 0.11 [0.04, 0.18] | 0.17 [0.11, 0.23] | 0.06 [-0.04, 0.16] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | f16/f16 | 512.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q8_0 | 272.0 | 0.01 [-0.04, 0.04] | -0.02 [-0.04, 0.00] | -0.02 [-0.06, 0.02] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/q4_0 | 144.0 | 0.26 [0.16, 0.38] | 0.33 [0.24, 0.42] | 0.07 [-0.08, 0.21] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q4_0 | 208.0 | 0.11 [0.04, 0.18] | 0.15 [0.07, 0.22] | 0.04 [-0.07, 0.14] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | f16/f16 | 512.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q8_0 | 272.0 | 0.01 [-0.04, 0.04] | -0.01 [-0.04, 0.01] | -0.02 [-0.07, 0.03] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q4_0/q4_0 | 144.0 | 0.26 [0.16, 0.38] | 0.23 [0.14, 0.33] | -0.03 [-0.18, 0.11] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q4_0 | 208.0 | 0.11 [0.04, 0.18] | 0.14 [0.09, 0.19] | 0.03 [-0.06, 0.12] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | f16/f16 | 512.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q8_0 | 272.0 | 0.01 [-0.04, 0.04] | 0.01 [-0.01, 0.04] | 0.01 [-0.04, 0.05] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q4_0/q4_0 | 144.0 | 0.26 [0.16, 0.38] | 0.26 [0.16, 0.36] | 0.00 [-0.15, 0.15] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q4_0 | 208.0 | 0.11 [0.04, 0.18] | 0.13 [0.08, 0.18] | 0.02 [-0.06, 0.10] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | f16/f16 | 512.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q8_0 | 272.0 | 0.01 [-0.04, 0.04] | -0.02 [-0.05, 0.01] | -0.03 [-0.07, 0.02] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q4_0/q4_0 | 144.0 | 0.26 [0.16, 0.38] | 0.15 [0.07, 0.23] | -0.11 [-0.28, 0.04] |
| olmo-2-1124-7b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q4_0 | 208.0 | 0.11 [0.04, 0.18] | 0.05 [0.00, 0.11] | -0.06 [-0.15, 0.04] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | f16/f16 | 144.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q8_0 | 76.5 | -0.00 [-0.04, 0.04] | 0.02 [-0.01, 0.05] | 0.02 [-0.03, 0.08] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q4_0/q4_0 | 40.5 | 1.94 [1.23, 2.79] | 1.61 [1.26, 2.00] | -0.32 [-1.27, 0.48] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q4_0 | 58.5 | -0.03 [-0.09, 0.03] | 0.11 [0.05, 0.17] | 0.14 [0.06, 0.22] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | f16/f16 | 144.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q8_0 | 76.5 | -0.00 [-0.04, 0.04] | -0.00 [-0.03, 0.03] | -0.00 [-0.06, 0.06] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/q4_0 | 40.5 | 1.94 [1.23, 2.79] | 1.70 [1.39, 2.01] | -0.24 [-1.18, 0.56] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q4_0 | 58.5 | -0.03 [-0.09, 0.03] | 0.07 [-0.01, 0.13] | 0.10 [0.01, 0.18] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | f16/f16 | 144.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q8_0 | 76.5 | -0.00 [-0.04, 0.04] | 0.00 [-0.04, 0.05] | 0.00 [-0.06, 0.06] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q4_0/q4_0 | 40.5 | 1.94 [1.23, 2.79] | 2.29 [1.83, 2.78] | 0.36 [-0.53, 1.17] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q4_0 | 58.5 | -0.03 [-0.09, 0.03] | 0.16 [0.09, 0.23] | 0.19 [0.10, 0.27] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | f16/f16 | 144.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q8_0 | 76.5 | -0.00 [-0.04, 0.04] | -0.01 [-0.05, 0.02] | -0.01 [-0.06, 0.04] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q4_0/q4_0 | 40.5 | 1.94 [1.23, 2.79] | 2.06 [1.33, 3.13] | 0.12 [-0.99, 1.37] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q4_0 | 58.5 | -0.03 [-0.09, 0.03] | 0.03 [-0.04, 0.10] | 0.06 [-0.02, 0.14] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | f16/f16 | 144.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q8_0 | 76.5 | -0.00 [-0.04, 0.04] | 0.00 [-0.04, 0.04] | 0.00 [-0.05, 0.05] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q4_0/q4_0 | 40.5 | 1.94 [1.23, 2.79] | 1.55 [1.21, 1.93] | -0.39 [-1.25, 0.34] |
| qwen3-8b-base-nobos | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q4_0 | 58.5 | -0.03 [-0.09, 0.03] | 0.07 [-0.01, 0.14] | 0.10 [0.01, 0.18] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q8_0 | 102.0 | -0.01 [-0.03, 0.02] | 0.00 [-0.03, 0.03] | 0.01 [-0.03, 0.04] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q4_0/q4_0 | 54.0 | 0.43 [0.32, 0.54] | 0.80 [0.65, 0.94] | 0.37 [0.21, 0.52] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q4_0 | 78.0 | 0.07 [0.03, 0.12] | 0.24 [0.17, 0.30] | 0.16 [0.09, 0.23] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q8_0 | 102.0 | -0.01 [-0.03, 0.02] | 0.01 [-0.02, 0.03] | 0.01 [-0.02, 0.05] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/q4_0 | 54.0 | 0.43 [0.32, 0.54] | 0.71 [0.60, 0.83] | 0.29 [0.12, 0.45] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q4_0 | 78.0 | 0.07 [0.03, 0.12] | 0.15 [0.08, 0.21] | 0.08 [0.00, 0.15] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q8_0 | 102.0 | -0.01 [-0.03, 0.02] | -0.01 [-0.03, 0.01] | -0.00 [-0.04, 0.03] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q4_0/q4_0 | 54.0 | 0.43 [0.32, 0.54] | 0.75 [0.63, 0.88] | 0.33 [0.14, 0.51] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q4_0 | 78.0 | 0.07 [0.03, 0.12] | 0.23 [0.16, 0.30] | 0.16 [0.09, 0.23] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q8_0 | 102.0 | -0.01 [-0.03, 0.02] | 0.01 [-0.02, 0.03] | 0.01 [-0.02, 0.05] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q4_0/q4_0 | 54.0 | 0.43 [0.32, 0.54] | 0.70 [0.60, 0.81] | 0.27 [0.14, 0.41] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q4_0 | 78.0 | 0.07 [0.03, 0.12] | 0.19 [0.14, 0.25] | 0.12 [0.05, 0.20] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q8_0 | 102.0 | -0.01 [-0.03, 0.02] | 0.01 [-0.01, 0.03] | 0.01 [-0.02, 0.04] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q4_0/q4_0 | 54.0 | 0.43 [0.32, 0.54] | 0.54 [0.43, 0.66] | 0.11 [-0.05, 0.27] |
| spectra-floatlm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q4_0 | 78.0 | 0.07 [0.03, 0.12] | 0.16 [0.10, 0.21] | 0.08 [0.02, 0.16] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q8_0 | 143.4 | -0.01 [-0.03, 0.02] | -0.01 [-0.03, 0.01] | -0.01 [-0.04, 0.02] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q4_0/q4_0 | 75.9 | 0.41 [0.30, 0.51] | 0.56 [0.42, 0.70] | 0.16 [0.01, 0.30] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q4_0 | 109.7 | 0.03 [-0.01, 0.07] | 0.11 [0.05, 0.18] | 0.08 [0.01, 0.16] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q8_0 | 143.4 | -0.01 [-0.03, 0.02] | 0.02 [-0.02, 0.06] | 0.02 [-0.02, 0.07] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/q4_0 | 75.9 | 0.41 [0.30, 0.51] | 0.88 [0.62, 1.16] | 0.47 [0.23, 0.73] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q4_0 | 109.7 | 0.03 [-0.01, 0.07] | 0.33 [0.15, 0.53] | 0.30 [0.13, 0.50] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q8_0 | 143.4 | -0.01 [-0.03, 0.02] | 0.00 [-0.02, 0.03] | 0.01 [-0.02, 0.04] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q4_0/q4_0 | 75.9 | 0.41 [0.30, 0.51] | 0.60 [0.50, 0.70] | 0.19 [0.04, 0.34] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q4_0 | 109.7 | 0.03 [-0.01, 0.07] | 0.11 [0.05, 0.17] | 0.08 [-0.00, 0.16] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q8_0 | 143.4 | -0.01 [-0.03, 0.02] | -0.07 [-0.25, 0.03] | -0.07 [-0.25, 0.04] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q4_0/q4_0 | 75.9 | 0.41 [0.30, 0.51] | 0.39 [-0.13, 0.73] | -0.02 [-0.56, 0.35] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q4_0 | 109.7 | 0.03 [-0.01, 0.07] | 0.29 [0.10, 0.61] | 0.26 [0.05, 0.60] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q8_0 | 143.4 | -0.01 [-0.03, 0.02] | 0.03 [-0.00, 0.07] | 0.04 [-0.00, 0.08] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q4_0/q4_0 | 75.9 | 0.41 [0.30, 0.51] | 0.57 [0.38, 0.78] | 0.16 [-0.03, 0.38] |
| spectra-floatlm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q4_0 | 109.7 | 0.03 [-0.01, 0.07] | 0.15 [0.06, 0.25] | 0.12 [0.02, 0.23] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q8_0 | 102.0 | 0.00 [-0.01, 0.02] | -0.01 [-0.02, 0.00] | -0.01 [-0.03, 0.01] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q4_0/q4_0 | 54.0 | 0.04 [-0.02, 0.11] | 0.14 [0.08, 0.20] | 0.10 [0.02, 0.18] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q4_0 | 78.0 | -0.00 [-0.05, 0.04] | 0.03 [-0.01, 0.07] | 0.03 [-0.02, 0.08] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q8_0 | 102.0 | 0.00 [-0.01, 0.02] | -0.00 [-0.02, 0.01] | -0.01 [-0.03, 0.01] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/q4_0 | 54.0 | 0.04 [-0.02, 0.11] | 0.15 [0.10, 0.20] | 0.10 [0.03, 0.18] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q4_0 | 78.0 | -0.00 [-0.05, 0.04] | 0.06 [0.03, 0.09] | 0.06 [0.02, 0.11] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q8_0 | 102.0 | 0.00 [-0.01, 0.02] | 0.01 [-0.01, 0.03] | 0.00 [-0.02, 0.03] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q4_0/q4_0 | 54.0 | 0.04 [-0.02, 0.11] | 0.17 [0.12, 0.22] | 0.12 [0.05, 0.20] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q4_0 | 78.0 | -0.00 [-0.05, 0.04] | 0.05 [0.02, 0.09] | 0.06 [-0.00, 0.11] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q8_0 | 102.0 | 0.00 [-0.01, 0.02] | 0.00 [-0.01, 0.02] | -0.00 [-0.02, 0.02] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q4_0/q4_0 | 54.0 | 0.04 [-0.02, 0.11] | 0.19 [0.14, 0.25] | 0.15 [0.07, 0.23] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q4_0 | 78.0 | -0.00 [-0.05, 0.04] | 0.04 [0.01, 0.08] | 0.05 [-0.01, 0.10] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | f16/f16 | 192.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q8_0 | 102.0 | 0.00 [-0.01, 0.02] | 0.00 [-0.01, 0.02] | -0.00 [-0.02, 0.02] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q4_0/q4_0 | 54.0 | 0.04 [-0.02, 0.11] | 0.22 [0.16, 0.27] | 0.17 [0.09, 0.25] |
| spectra-trilm-1.5b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q4_0 | 78.0 | -0.00 [-0.05, 0.04] | 0.06 [0.03, 0.09] | 0.06 [0.01, 0.11] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q8_0 | 143.4 | -0.01 [-0.02, 0.01] | -0.00 [-0.02, 0.01] | 0.00 [-0.01, 0.02] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q4_0/q4_0 | 75.9 | 0.06 [0.02, 0.11] | 0.14 [0.09, 0.18] | 0.07 [0.01, 0.14] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (UK) | q8_0/q4_0 | 109.7 | 0.01 [-0.02, 0.03] | 0.05 [0.01, 0.09] | 0.05 [-0.01, 0.10] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q8_0 | 143.4 | -0.01 [-0.02, 0.01] | -0.01 [-0.02, 0.00] | -0.00 [-0.02, 0.01] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q4_0/q4_0 | 75.9 | 0.06 [0.02, 0.11] | 0.10 [0.04, 0.17] | 0.04 [-0.05, 0.13] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (BG) | q8_0/q4_0 | 109.7 | 0.01 [-0.02, 0.03] | 0.05 [0.02, 0.09] | 0.05 [0.00, 0.09] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q8_0 | 143.4 | -0.01 [-0.02, 0.01] | -0.00 [-0.02, 0.01] | 0.00 [-0.01, 0.02] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q4_0/q4_0 | 75.9 | 0.06 [0.02, 0.11] | 0.12 [0.06, 0.18] | 0.06 [-0.02, 0.13] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (PL) | q8_0/q4_0 | 109.7 | 0.01 [-0.02, 0.03] | 0.06 [0.03, 0.10] | 0.06 [0.01, 0.11] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q8_0 | 143.4 | -0.01 [-0.02, 0.01] | -0.00 [-0.02, 0.01] | 0.00 [-0.02, 0.02] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q4_0/q4_0 | 75.9 | 0.06 [0.02, 0.11] | 0.13 [0.08, 0.19] | 0.07 [-0.00, 0.14] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (CS) | q8_0/q4_0 | 109.7 | 0.01 [-0.02, 0.03] | 0.04 [0.00, 0.08] | 0.04 [-0.01, 0.09] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | f16/f16 | 270.0 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q8_0 | 143.4 | -0.01 [-0.02, 0.01] | 0.01 [-0.01, 0.02] | 0.01 [-0.01, 0.03] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q4_0/q4_0 | 75.9 | 0.06 [0.02, 0.11] | 0.10 [0.04, 0.15] | 0.03 [-0.04, 0.11] |
| spectra-trilm-2.4b | llama.cpp 7b923e60a / cuda / q8_0 / 2 | passed | flores11 (DE) | q8_0/q4_0 | 109.7 | 0.01 [-0.02, 0.03] | 0.05 [0.01, 0.09] | 0.04 [0.00, 0.08] |

### P12a (rot on)
| run | K/V | verdict | rel_EN, % [95% CI] |
|---|---|---|---|
| flores32/uk/gemma-3-12b-it.cuda.q8_0 | q4_0_f16 | confirmed | -0.38 [-0.60, -0.16] |
| flores32/uk/gemma-3-12b-it.cuda.q8_0 | q4_0_q4_0 | confirmed | -0.27 [-0.52, -0.01] |
| flores32/uk/lapa-12b-pt.cuda.q8_0 | q4_0_f16 | confirmed | 0.15 [-0.01, 0.29] |
| flores32/uk/lapa-12b-pt.cuda.q8_0 | q4_0_q4_0 | confirmed | 0.23 [0.11, 0.37] |
| flores32/uk/mamaylm-gemma-3-12b-it-v1.0.cuda.q8_0 | q4_0_f16 | confirmed | -0.08 [-0.30, 0.14] |
| flores32/uk/mamaylm-gemma-3-12b-it-v1.0.cuda.q8_0 | q4_0_q4_0 | confirmed | 0.06 [-0.14, 0.26] |
| flores32/uk/olmo-2-1124-7b.cuda.q8_0 | q4_0_f16 | confirmed | 0.07 [-0.08, 0.22] |
| flores32/uk/olmo-2-1124-7b.cuda.q8_0 | q4_0_q4_0 | confirmed | 0.24 [0.05, 0.44] |
| flores32/uk/qwen3-8b-base-nobos.cuda.q8_0 | q4_0_f16 | confirmed | 0.56 [-0.03, 1.21] |
| flores32/uk/qwen3-8b-base-nobos.cuda.q8_0 | q4_0_q4_0 | confirmed | 0.55 [0.04, 1.09] |
| flores32/uk/qwen3-8b-base.cuda.q8_0 | q4_0_f16 | confirmed | 0.67 [-0.31, 1.67] |
| flores32/uk/qwen3-8b-base.cuda.q8_0 | q4_0_q4_0 | confirmed | 0.05 [-0.66, 0.73] |

### P12a (rot off)
| run | K/V | verdict | rel_EN, % [95% CI] |
|---|---|---|---|
| flores32/uk/gemma-3-12b-it.cuda-norot.q8_0 | q4_0_f16 | confirmed | -0.54 [-0.83, -0.24] |
| flores32/uk/gemma-3-12b-it.cuda-norot.q8_0 | q4_0_q4_0 | confirmed | -0.58 [-0.94, -0.20] |
| flores32/uk/lapa-12b-pt.cuda-norot.q8_0 | q4_0_f16 | confirmed | 0.29 [0.09, 0.49] |
| flores32/uk/lapa-12b-pt.cuda-norot.q8_0 | q4_0_q4_0 | confirmed | 0.38 [0.17, 0.60] |
| flores32/uk/mamaylm-gemma-3-12b-it-v1.0.cuda-norot.q8_0 | q4_0_f16 | confirmed | 0.33 [0.07, 0.57] |
| flores32/uk/mamaylm-gemma-3-12b-it-v1.0.cuda-norot.q8_0 | q4_0_q4_0 | confirmed | 0.42 [0.18, 0.67] |
| flores32/uk/olmo-2-1124-7b.cuda-norot.q8_0 | q4_0_f16 | confirmed | 0.09 [-0.11, 0.25] |
| flores32/uk/olmo-2-1124-7b.cuda-norot.q8_0 | q4_0_q4_0 | confirmed | 0.46 [0.26, 0.67] |
| flores32/uk/qwen3-8b-base-nobos.cuda-norot.q8_0 | q4_0_f16 | confirmed | 1.11 [0.57, 1.67] |
| flores32/uk/qwen3-8b-base-nobos.cuda-norot.q8_0 | q4_0_q4_0 | confirmed | 1.28 [0.65, 1.92] |

### P12b (rot on)
| run | K/V | verdict | rel_EN, % [95% CI] |
|---|---|---|---|
| flores32/uk/eurollm-9b-instruct.cuda.q8_0 | q4_0_f16 | confirmed | 0.12 [-0.01, 0.27] |
| flores32/uk/eurollm-9b-instruct.cuda.q8_0 | q4_0_q4_0 | confirmed | 0.17 [0.03, 0.31] |
| flores32/uk/llama-3.1-8b.cuda.q8_0 | q4_0_f16 | confirmed | 0.19 [-0.01, 0.39] |
| flores32/uk/llama-3.1-8b.cuda.q8_0 | q4_0_q4_0 | confirmed | 0.26 [0.04, 0.48] |
| flores32/uk/mistral-7b-v0.3.cuda.q8_0 | q4_0_f16 | confirmed | 0.09 [-0.03, 0.22] |
| flores32/uk/mistral-7b-v0.3.cuda.q8_0 | q4_0_q4_0 | confirmed | 0.20 [0.03, 0.37] |

### P12b (rot off)
| run | K/V | verdict | rel_EN, % [95% CI] |
|---|---|---|---|
| flores32/uk/eurollm-9b-instruct.cuda-norot.q8_0 | q4_0_f16 | confirmed | 0.55 [0.33, 0.77] |
| flores32/uk/eurollm-9b-instruct.cuda-norot.q8_0 | q4_0_q4_0 | confirmed | 0.55 [0.28, 0.82] |
| flores32/uk/llama-3.1-8b.cuda-norot.q8_0 | q4_0_f16 | confirmed | 0.21 [-0.15, 0.53] |
| flores32/uk/llama-3.1-8b.cuda-norot.q8_0 | q4_0_q4_0 | confirmed | 0.23 [-0.11, 0.54] |
| flores32/uk/mistral-7b-v0.3.cuda-norot.q8_0 | q4_0_f16 | confirmed | 0.18 [0.03, 0.32] |
| flores32/uk/mistral-7b-v0.3.cuda-norot.q8_0 | q4_0_q4_0 | confirmed | 0.27 [0.10, 0.44] |

### P12c (q8_0/q8_0, rot on)
| run | verdict | R, pp [95% CI] |
|---|---|---|
| flores32/uk/eurollm-9b-instruct.cuda.q8_0 | confirmed | -0.04 [-0.08, -0.00] |
| flores32/uk/gemma-3-12b-it.cuda.q8_0 | confirmed | 0.03 [-0.07, 0.13] |
| flores32/uk/lapa-12b-pt.cuda.q8_0 | confirmed | 0.01 [-0.02, 0.05] |
| flores32/uk/llama-3.1-8b.cuda.q8_0 | confirmed | -0.07 [-0.15, -0.00] |
| flores32/uk/mamaylm-gemma-3-12b-it-v1.0.cuda.q8_0 | confirmed | -0.03 [-0.08, 0.02] |
| flores32/uk/mistral-7b-v0.3.cuda.q8_0 | confirmed | 0.04 [-0.01, 0.08] |
| flores32/uk/olmo-2-1124-7b.cuda.q8_0 | confirmed | 0.00 [-0.04, 0.05] |
| flores32/uk/qwen3-8b-base-nobos.cuda.q8_0 | confirmed | -0.05 [-0.18, 0.06] |
| flores32/uk/qwen3-8b-base.cuda.q8_0 | inconclusive | -0.17 [-0.48, 0.08] |
| flores32/uk/spectra-floatlm-1.5b.cpu-avx2-kaggle.q8_0 | confirmed | -0.01 [-0.06, 0.04] |
| flores32/uk/spectra-floatlm-1.5b.cuda.q8_0 | confirmed | -0.01 [-0.05, 0.03] |
| flores32/uk/spectra-floatlm-2.4b.cpu-avx2-kaggle.q8_0 | confirmed | -0.00 [-0.05, 0.05] |
| flores32/uk/spectra-floatlm-2.4b.cuda.q8_0 | confirmed | -0.02 [-0.08, 0.03] |
| flores32/uk/spectra-trilm-1.5b.cpu-avx2-kaggle.q8_0 | confirmed | -0.01 [-0.03, 0.01] |
| flores32/uk/spectra-trilm-1.5b.cuda.q8_0 | confirmed | 0.03 [-0.00, 0.06] |
| flores32/uk/spectra-trilm-2.4b.cpu-avx2-kaggle.q8_0 | confirmed | -0.02 [-0.04, 0.01] |
| flores32/uk/spectra-trilm-2.4b.cuda.q8_0 | confirmed | 0.02 [-0.02, 0.05] |

### P12c (q8_0/q8_0, rot off)
| run | verdict | R, pp [95% CI] |
|---|---|---|
| flores32/uk/eurollm-9b-instruct.cuda-norot.q8_0 | confirmed | 0.00 [-0.05, 0.06] |
| flores32/uk/gemma-3-12b-it.cuda-norot.q8_0 | confirmed | 0.06 [-0.02, 0.14] |
| flores32/uk/lapa-12b-pt.cuda-norot.q8_0 | confirmed | 0.01 [-0.04, 0.05] |
| flores32/uk/llama-3.1-8b.cuda-norot.q8_0 | confirmed | -0.10 [-0.19, -0.02] |
| flores32/uk/mamaylm-gemma-3-12b-it-v1.0.cuda-norot.q8_0 | confirmed | -0.01 [-0.07, 0.05] |
| flores32/uk/mistral-7b-v0.3.cuda-norot.q8_0 | confirmed | 0.05 [0.00, 0.09] |
| flores32/uk/olmo-2-1124-7b.cuda-norot.q8_0 | confirmed | 0.01 [-0.05, 0.07] |
| flores32/uk/qwen3-8b-base-nobos.cuda-norot.q8_0 | inconclusive | 0.14 [-0.00, 0.29] |
| flores32/uk/spectra-floatlm-1.5b.cuda-norot.q8_0 | confirmed | -0.03 [-0.08, 0.02] |
| flores32/uk/spectra-floatlm-2.4b.cuda-norot.q8_0 | confirmed | -0.01 [-0.06, 0.04] |
| flores32/uk/spectra-trilm-1.5b.cuda-norot.q8_0 | confirmed | 0.02 [-0.01, 0.05] |
| flores32/uk/spectra-trilm-2.4b.cuda-norot.q8_0 | confirmed | 0.01 [-0.01, 0.04] |

### Rotation on vs off (Q8_0, FLORES-32 UK)
| model | K/V | rel_EN on | rel_EN off | Δrel_EN (off−on) | R on | R off | ΔR (off−on) [95% CI] | f16/f16 ΔPPL EN/UK |
|---|---|---|---|---|---|---|---|---|
| eurollm-9b-instruct | q8_0_q8_0 | 0.02 | 0.01 | -0.01 | -0.04 | +0.00 | +0.04 [-0.00, +0.10] | +0.0000/+0.0000 |
| eurollm-9b-instruct | q4_0_f16 | 0.12 | 0.55 | +0.42 | +0.08 | -0.14 | -0.22 [-0.55, +0.13] | +0.0000/+0.0000 |
| eurollm-9b-instruct | f16_q4_0 | 0.03 | 0.06 | +0.04 | -0.07 | -0.01 | +0.06 [-0.10, +0.23] | +0.0000/+0.0000 |
| eurollm-9b-instruct | q4_0_q4_0 | 0.17 | 0.55 | +0.38 | +0.05 | -0.15 | -0.20 [-0.53, +0.10] | +0.0000/+0.0000 |
| gemma-3-12b-it | q8_0_q8_0 | -0.02 | 0.01 | +0.02 | +0.03 | +0.06 | +0.02 [-0.07, +0.12] | +0.0000/+0.0000 |
| gemma-3-12b-it | q4_0_f16 | -0.38 | -0.54 | -0.16 | -0.05 | +0.14 | +0.20 [-0.40, +0.79] | +0.0000/+0.0000 |
| gemma-3-12b-it | f16_q4_0 | 0.03 | -0.09 | -0.12 | -0.06 | +0.16 | +0.22 [+0.02, +0.42] | +0.0000/+0.0000 |
| gemma-3-12b-it | q4_0_q4_0 | -0.27 | -0.58 | -0.31 | -0.24 | +0.22 | +0.46 [-0.20, +1.09] | +0.0000/+0.0000 |
| lapa-12b-pt | q8_0_q8_0 | 0.00 | -0.01 | -0.01 | +0.01 | +0.01 | -0.00 [-0.05, +0.04] | +0.0000/+0.0000 |
| lapa-12b-pt | q4_0_f16 | 0.15 | 0.29 | +0.14 | +0.11 | +0.21 | +0.10 [-0.25, +0.39] | +0.0000/+0.0000 |
| lapa-12b-pt | f16_q4_0 | 0.06 | -0.00 | -0.06 | -0.05 | -0.02 | +0.03 [-0.10, +0.16] | +0.0000/+0.0000 |
| lapa-12b-pt | q4_0_q4_0 | 0.23 | 0.38 | +0.15 | +0.07 | +0.16 | +0.09 [-0.17, +0.35] | +0.0000/+0.0000 |
| llama-3.1-8b | q8_0_q8_0 | 0.04 | 0.06 | +0.02 | -0.07 | -0.10 | -0.03 [-0.08, +0.02] | +0.0000/+0.0000 |
| llama-3.1-8b | q4_0_f16 | 0.19 | 0.21 | +0.02 | +0.31 | +0.74 | +0.42 [-0.02, +0.88] | +0.0000/+0.0000 |
| llama-3.1-8b | f16_q4_0 | 0.15 | 0.09 | -0.06 | -0.11 | -0.02 | +0.08 [-0.14, +0.32] | +0.0000/+0.0000 |
| llama-3.1-8b | q4_0_q4_0 | 0.26 | 0.23 | -0.04 | +0.20 | +0.67 | +0.47 [+0.06, +0.88] | +0.0000/+0.0000 |
| mamaylm-gemma-3-12b-it-v1.0 | q8_0_q8_0 | 0.03 | 0.01 | -0.02 | -0.03 | -0.01 | +0.02 [-0.05, +0.09] | +0.0000/+0.0000 |
| mamaylm-gemma-3-12b-it-v1.0 | q4_0_f16 | -0.08 | 0.33 | +0.41 | +0.37 | +0.02 | -0.35 [-0.80, +0.08] | +0.0000/+0.0000 |
| mamaylm-gemma-3-12b-it-v1.0 | f16_q4_0 | 0.04 | -0.05 | -0.09 | -0.04 | +0.08 | +0.12 [-0.08, +0.31] | +0.0000/+0.0000 |
| mamaylm-gemma-3-12b-it-v1.0 | q4_0_q4_0 | 0.06 | 0.42 | +0.36 | +0.39 | +0.09 | -0.30 [-0.74, +0.13] | +0.0000/+0.0000 |
| mistral-7b-v0.3 | q8_0_q8_0 | -0.01 | 0.02 | +0.02 | +0.04 | +0.05 | +0.01 [-0.03, +0.04] | +0.0000/+0.0000 |
| mistral-7b-v0.3 | q4_0_f16 | 0.09 | 0.18 | +0.08 | +0.26 | +0.29 | +0.03 [-0.32, +0.37] | +0.0000/+0.0000 |
| mistral-7b-v0.3 | f16_q4_0 | 0.03 | 0.06 | +0.03 | -0.02 | -0.01 | +0.01 [-0.14, +0.16] | +0.0000/+0.0000 |
| mistral-7b-v0.3 | q4_0_q4_0 | 0.20 | 0.27 | +0.07 | +0.05 | +0.22 | +0.17 [-0.11, +0.45] | +0.0000/+0.0000 |
| olmo-2-1124-7b | q8_0_q8_0 | -0.01 | -0.03 | -0.02 | +0.00 | +0.01 | +0.01 [-0.04, +0.06] | +0.0000/+0.0000 |
| olmo-2-1124-7b | q4_0_f16 | 0.07 | 0.09 | +0.02 | +0.06 | +0.24 | +0.18 [-0.09, +0.49] | +0.0000/+0.0000 |
| olmo-2-1124-7b | f16_q4_0 | 0.11 | 0.20 | +0.09 | +0.00 | +0.09 | +0.09 [-0.12, +0.27] | +0.0000/+0.0000 |
| olmo-2-1124-7b | q4_0_q4_0 | 0.24 | 0.46 | +0.22 | +0.10 | +0.11 | +0.01 [-0.35, +0.35] | +0.0000/+0.0000 |
| qwen3-8b-base-nobos | q8_0_q8_0 | 0.03 | -0.14 | -0.17 | -0.05 | +0.14 | +0.19 [+0.02, +0.36] | +0.0000/+0.0000 |
| qwen3-8b-base-nobos | q4_0_f16 | 0.56 | 1.11 | +0.55 | +1.00 | +0.85 | -0.15 [-1.14, +0.89] | +0.0000/+0.0000 |
| qwen3-8b-base-nobos | f16_q4_0 | 0.11 | 0.09 | -0.03 | +0.04 | +0.11 | +0.08 [-0.15, +0.30] | +0.0000/+0.0000 |
| qwen3-8b-base-nobos | q4_0_q4_0 | 0.55 | 1.28 | +0.73 | +1.17 | +0.98 | -0.19 [-1.22, +0.86] | +0.0000/+0.0000 |
| spectra-floatlm-1.5b | q8_0_q8_0 | 0.01 | 0.02 | +0.01 | -0.01 | -0.03 | -0.02 [-0.07, +0.04] | +0.0000/+0.0000 |
| spectra-floatlm-1.5b | q4_0_f16 | 0.19 | 0.96 | +0.77 | +0.48 | +0.61 | +0.13 [-0.28, +0.54] | +0.0000/+0.0000 |
| spectra-floatlm-1.5b | f16_q4_0 | 0.11 | 0.09 | -0.02 | +0.01 | +0.17 | +0.17 [-0.03, +0.35] | +0.0000/+0.0000 |
| spectra-floatlm-1.5b | q4_0_q4_0 | 0.29 | 1.06 | +0.77 | +0.50 | +0.73 | +0.23 [-0.18, +0.64] | +0.0000/+0.0000 |
| spectra-floatlm-2.4b | q8_0_q8_0 | 0.03 | 0.02 | -0.01 | -0.02 | -0.01 | +0.01 [-0.05, +0.07] | +0.0000/+0.0000 |
| spectra-floatlm-2.4b | q4_0_f16 | 0.15 | 0.74 | +0.59 | +0.37 | +0.33 | -0.05 [-0.46, +0.35] | +0.0000/+0.0000 |
| spectra-floatlm-2.4b | f16_q4_0 | 0.05 | 0.10 | +0.05 | +0.08 | +0.11 | +0.03 [-0.10, +0.15] | +0.0000/+0.0000 |
| spectra-floatlm-2.4b | q4_0_q4_0 | 0.18 | 0.69 | +0.51 | +0.39 | +0.57 | +0.18 [-0.18, +0.55] | +0.0000/+0.0000 |
| spectra-trilm-1.5b | q8_0_q8_0 | 0.01 | -0.00 | -0.01 | +0.03 | +0.02 | -0.00 [-0.04, +0.03] | +0.0000/+0.0000 |
| spectra-trilm-1.5b | q4_0_f16 | 0.06 | 0.01 | -0.04 | +0.01 | +0.16 | +0.15 [-0.00, +0.31] | +0.0000/+0.0000 |
| spectra-trilm-1.5b | f16_q4_0 | 0.06 | 0.07 | +0.01 | +0.01 | +0.00 | -0.01 [-0.10, +0.09] | +0.0000/+0.0000 |
| spectra-trilm-1.5b | q4_0_q4_0 | 0.11 | 0.17 | +0.06 | +0.08 | +0.12 | +0.04 [-0.13, +0.21] | +0.0000/+0.0000 |
| spectra-trilm-2.4b | q8_0_q8_0 | -0.01 | 0.00 | +0.01 | +0.02 | +0.01 | -0.01 [-0.03, +0.02] | +0.0000/+0.0000 |
| spectra-trilm-2.4b | q4_0_f16 | 0.08 | 0.08 | -0.00 | +0.04 | +0.06 | +0.03 [-0.12, +0.18] | +0.0000/+0.0000 |
| spectra-trilm-2.4b | f16_q4_0 | 0.03 | 0.02 | -0.01 | +0.06 | +0.07 | +0.01 [-0.06, +0.09] | +0.0000/+0.0000 |
| spectra-trilm-2.4b | q4_0_q4_0 | 0.07 | 0.11 | +0.05 | +0.09 | +0.06 | -0.03 [-0.19, +0.12] | +0.0000/+0.0000 |

### P12d (rel_EN >= 1%)
| cell | verdict | rel_EN, % | R, pp [95% CI] |
|---|---|---|---|
| flores32/uk/qwen3-8b-base-nobos.cuda.q3_k_m:q4_0_q4_0 | inconclusive | 2.09 | 0.40 [-0.94, 1.71] |
| flores32/uk/qwen3-8b-base-nobos.cuda.q4_k_m:q4_0_q4_0 | inconclusive | 1.13 | 0.03 [-1.13, 1.13] |
| flores32/uk/qwen3-8b-base-nobos.cuda.q4_k_m:q4_0_q8_0 | inconclusive | 1.04 | 0.09 [-0.98, 1.09] |
| flores32/uk/qwen3-8b-base.cuda.q4_k_m:q4_0_q4_0 | inconclusive | 1.38 | 1.07 [-0.42, 2.63] |
| flores32/uk/qwen3-8b-base.cuda.q4_k_m:q4_0_f16 | inconclusive | 1.25 | 0.78 [-0.49, 2.15] |
| flores32/uk/qwen3-8b-base.cuda.q4_k_m:q4_0_q8_0 | inconclusive | 1.56 | 0.97 [-0.22, 2.31] |

### P12e (weights x cache, q4_0/q4_0)
| model.backend | verdict | R(Q8_0) | R(Q4_K_M) | ΔR (Q4_K_M − Q8_0) [95% CI] | I_pp (shared Q8_0 base) |
|---|---|---|---|---|---|
| eurollm-9b-instruct.cuda | inconclusive | 0.05 | -0.10 | -0.15 [-0.42, 0.12] | -0.15 [-0.42, 0.12] |
| gemma-3-12b-it.cuda | inconclusive | -0.24 | 0.19 | 0.43 [-0.13, 0.99] | 0.43 [-0.13, 0.99] |
| lapa-12b-pt.cuda | inconclusive | 0.07 | -0.08 | -0.15 [-0.48, 0.19] | -0.15 [-0.48, 0.19] |
| llama-3.1-8b.cuda | inconclusive | 0.20 | 0.33 | 0.13 [-0.19, 0.45] | 0.14 [-0.18, 0.46] |
| mamaylm-gemma-3-12b-it-v1.0.cuda | inconclusive | 0.39 | 0.22 | -0.17 [-0.54, 0.20] | -0.17 [-0.54, 0.20] |
| mistral-7b-v0.3.cuda | inconclusive | 0.05 | 0.15 | 0.10 [-0.11, 0.33] | 0.10 [-0.11, 0.33] |
| olmo-2-1124-7b.cuda | inconclusive | 0.10 | 0.16 | 0.06 [-0.22, 0.33] | 0.07 [-0.21, 0.33] |
| qwen3-8b-base.cuda | inconclusive | 1.50 | 1.07 | -0.43 [-1.86, 0.98] | -0.39 [-1.83, 1.03] |
| qwen3-8b-base-nobos.cuda | refuted | 1.17 | 0.03 | -1.14 [-2.03, -0.33] | -1.14 [-2.03, -0.32] |
| spectra-floatlm-1.5b.cuda | inconclusive | 0.50 | 0.58 | 0.08 [-0.22, 0.38] | 0.10 [-0.20, 0.40] |
| spectra-floatlm-2.4b.cuda | inconclusive | 0.39 | 0.45 | 0.06 [-0.19, 0.29] | 0.07 [-0.18, 0.30] |
| spectra-trilm-1.5b.cuda | inconclusive | 0.08 | 0.03 | -0.05 [-0.16, 0.07] | -0.05 [-0.16, 0.07] |
| spectra-trilm-2.4b.cuda | inconclusive | 0.09 | 0.09 | 0.01 [-0.10, 0.12] | 0.01 [-0.10, 0.12] |

### P12f (Spectra TriLM vs FloatLM, q4_0/q4_0)
| pair | verdict | ratio_lt4(TriLM) | ratio_lt4(FloatLM) | Δ ratio_lt4 [95% CI] |
|---|---|---|---|---|
| spectra_1.5b_cuda_q8 | inconclusive | 1.99 | 1.42 | 0.57 [-0.49, 4.64] |
| spectra_2.4b_cuda_q8 | inconclusive | 1.11 | 1.61 | -0.50 [-1.61, 0.82] |
| spectra_1.5b_cpu_tq2 | inconclusive | 1.21 | 1.54 | -0.33 [-1.20, 1.50] |
| spectra_2.4b_cpu_tq2 | inconclusive | 1.34 | 1.30 | 0.04 [-0.81, 1.84] |
| spectra_1.5b_cpu_q8 | inconclusive | 1.05 | 1.54 | -0.49 [-1.43, 1.38] |
| spectra_2.4b_cpu_q8 | inconclusive | 0.95 | 1.30 | -0.35 [-1.14, 0.77] |
