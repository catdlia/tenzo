## W1

### qwen2.5-1.5b

**Спроба 1 (схеми без обертання проти рядків двигуна за замовчуванням)** — engine `qwen2.5-1.5b.cpu.f16`, simulator `qwen2.5-1.5b.cpu.legacy32`; завершено: True; **НЕ пройдено**; max |δ| = 0.10409
двигун: llama.cpp 7b923e6, FA=1; cpu; ваги F16; engine fp32 activations; CPU: Intel(R) Xeon(R) CPU @ 2.20GHz. Симулятор: tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz.

| конфігурація K/V | мова | схема симулятора | rel двигуна, % | rel симулятора, % | δ = ln ρ_sim − ln ρ_eng [95% CI] | τ | у межах |
|---|---|---|---|---|---|---|---|
| q4_0/f16 | EN | `ggml:q4_0:f16` | +139.28 | +165.53 | +0.10409 [+0.08397, +0.12531] | 0.02 | **ні** |
| q4_0/f16 | UK | `ggml:q4_0:f16` | +179.40 | +174.80 | -0.01659 [-0.03130, -0.00198] | 0.02 | так |
| f16/q4_0 | EN | `ggml:f16:q4_0` | +0.08 | +0.28 | +0.00202 [+0.00044, +0.00382] | 0.005 | так |
| f16/q4_0 | UK | `ggml:f16:q4_0` | +0.33 | +0.61 | +0.00272 [+0.00039, +0.00506] | 0.005 | так |
| q4_0/q4_0 | EN | `ggml:q4_0:q4_0` | +141.28 | +165.61 | +0.09608 [+0.07123, +0.12078] | 0.02 | **ні** |
| q4_0/q4_0 | UK | `ggml:q4_0:q4_0` | +180.50 | +174.98 | -0.01987 [-0.03400, -0.00541] | 0.02 | так |
| q8_0/q8_0 | EN | `ggml:q8_0:q8_0` | +0.02 | -0.02 | -0.00036 [-0.00139, +0.00067] | 0.005 | так |
| q8_0/q8_0 | UK | `ggml:q8_0:q8_0` | +0.34 | +0.34 | -0.00009 [-0.00184, +0.00169] | 0.005 | так |

**Спроба 1, вторинний набір** — engine `qwen2.5-1.5b.cpu.q8_0`, simulator `qwen2.5-1.5b.cpu.legacy32`; завершено: True; **НЕ пройдено**; max |δ| = 0.10916
двигун: llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U. Симулятор: tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz.

| конфігурація K/V | мова | схема симулятора | rel двигуна, % | rel симулятора, % | δ = ln ρ_sim − ln ρ_eng [95% CI] | τ | у межах |
|---|---|---|---|---|---|---|---|
| q4_0/f16 | EN | `ggml:q4_0:f16` | +138.07 | +165.53 | +0.10916 [+0.08869, +0.13013] | 0.02 | **ні** |
| q4_0/f16 | UK | `ggml:q4_0:f16` | +178.81 | +174.80 | -0.01449 [-0.02868, -0.00058] | 0.02 | так |
| f16/q4_0 | EN | `ggml:f16:q4_0` | -0.00 | +0.28 | +0.00285 [+0.00110, +0.00489] | 0.005 | так |
| f16/q4_0 | UK | `ggml:f16:q4_0` | +0.22 | +0.61 | +0.00383 [+0.00145, +0.00612] | 0.005 | так |
| q4_0/q4_0 | EN | `ggml:q4_0:q4_0` | +138.95 | +165.61 | +0.10579 [+0.08484, +0.12797] | 0.02 | **ні** |
| q4_0/q4_0 | UK | `ggml:q4_0:q4_0` | +178.53 | +174.98 | -0.01284 [-0.02446, -0.00056] | 0.02 | так |
| q8_0/q8_0 | EN | `ggml:q8_0:q8_0` | +0.03 | -0.02 | -0.00050 [-0.00169, +0.00065] | 0.005 | так |
| q8_0/q8_0 | UK | `ggml:q8_0:q8_0` | +0.27 | +0.34 | +0.00064 [-0.00124, +0.00264] | 0.005 | так |

**Спроба 2, плече H (схеми `hada` проти рядків двигуна за замовчуванням) — вирішує** — engine `qwen2.5-1.5b.cpu.f16`, simulator `qwen2.5-1.5b.cpu.legacy32.hada`; завершено: True; **пройдено**; max |δ| = 0.00126
двигун: llama.cpp 7b923e6, FA=1; cpu; ваги F16; engine fp32 activations; CPU: Intel(R) Xeon(R) CPU @ 2.20GHz. Симулятор: tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: AMD EPYC 7B12.

| конфігурація K/V | мова | схема симулятора | rel двигуна, % | rel симулятора, % | δ = ln ρ_sim − ln ρ_eng [95% CI] | τ | у межах |
|---|---|---|---|---|---|---|---|
| q4_0/f16 | EN | `ggml:q4_0:f16:hada` | +139.28 | +139.34 | +0.00025 [-0.00097, +0.00149] | 0.02 | так |
| q4_0/f16 | UK | `ggml:q4_0:f16:hada` | +179.40 | +179.45 | +0.00021 [-0.00057, +0.00092] | 0.02 | так |
| f16/q4_0 | EN | `ggml:f16:q4_0:hada` | +0.08 | +0.08 | -0.00003 [-0.00053, +0.00048] | 0.005 | так |
| f16/q4_0 | UK | `ggml:f16:q4_0:hada` | +0.33 | +0.33 | +0.00002 [-0.00031, +0.00036] | 0.005 | так |
| q4_0/q4_0 | EN | `ggml:q4_0:q4_0:hada` | +141.28 | +140.97 | -0.00126 [-0.00534, +0.00166] | 0.02 | так |
| q4_0/q4_0 | UK | `ggml:q4_0:q4_0:hada` | +180.50 | +180.33 | -0.00058 [-0.00160, +0.00033] | 0.02 | так |
| q8_0/q8_0 | EN | `ggml:q8_0:q8_0:hada` | +0.02 | +0.03 | +0.00006 [-0.00006, +0.00018] | 0.005 | так |
| q8_0/q8_0 | UK | `ggml:q8_0:q8_0:hada` | +0.34 | +0.34 | -0.00006 [-0.00014, +0.00003] | 0.005 | так |

**Спроба 2, плече H, вторинний набір** — engine `qwen2.5-1.5b.cpu.q8_0`, simulator `qwen2.5-1.5b.cpu.legacy32.hada`; завершено: True; **пройдено**; max |δ| = 0.00844
двигун: llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U. Симулятор: tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: AMD EPYC 7B12.

| конфігурація K/V | мова | схема симулятора | rel двигуна, % | rel симулятора, % | δ = ln ρ_sim − ln ρ_eng [95% CI] | τ | у межах |
|---|---|---|---|---|---|---|---|
| q4_0/f16 | EN | `ggml:q4_0:f16:hada` | +138.07 | +139.34 | +0.00532 [-0.00226, +0.01325] | 0.02 | так |
| q4_0/f16 | UK | `ggml:q4_0:f16:hada` | +178.81 | +179.45 | +0.00231 [-0.00299, +0.00735] | 0.02 | так |
| f16/q4_0 | EN | `ggml:f16:q4_0:hada` | -0.00 | +0.08 | +0.00080 [-0.00006, +0.00164] | 0.005 | так |
| f16/q4_0 | UK | `ggml:f16:q4_0:hada` | +0.22 | +0.33 | +0.00112 [-0.00040, +0.00257] | 0.005 | так |
| q4_0/q4_0 | EN | `ggml:q4_0:q4_0:hada` | +138.95 | +140.97 | +0.00844 [+0.00077, +0.01609] | 0.02 | так |
| q4_0/q4_0 | UK | `ggml:q4_0:q4_0:hada` | +178.53 | +180.33 | +0.00645 [+0.00097, +0.01230] | 0.02 | так |
| q8_0/q8_0 | EN | `ggml:q8_0:q8_0:hada` | +0.03 | +0.03 | -0.00008 [-0.00085, +0.00065] | 0.005 | так |
| q8_0/q8_0 | UK | `ggml:q8_0:q8_0:hada` | +0.27 | +0.34 | +0.00068 [-0.00013, +0.00146] | 0.005 | так |

**Спроба 2, плече P (схеми без обертання проти двигуна з `LLAMA_ATTN_ROT_DISABLE=1`) — повідомляється** — engine `qwen2.5-1.5b.cpu.q8_0.norot`, simulator `qwen2.5-1.5b.cpu.legacy32`; завершено: True; **пройдено**; max |δ| = 0.00156
двигун: llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U. Симулятор: tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz.

| конфігурація K/V | мова | схема симулятора | rel двигуна, % | rel симулятора, % | δ = ln ρ_sim − ln ρ_eng [95% CI] | τ | у межах |
|---|---|---|---|---|---|---|---|
| q4_0/f16 | EN | `ggml:q4_0:f16` | +165.60 | +165.53 | -0.00029 [-0.00368, +0.00329] | 0.02 | так |
| q4_0/f16 | UK | `ggml:q4_0:f16` | +174.50 | +174.80 | +0.00109 [-0.00065, +0.00280] | 0.02 | так |
| f16/q4_0 | EN | `ggml:f16:q4_0` | +0.13 | +0.28 | +0.00156 [-0.00020, +0.00346] | 0.005 | так |
| f16/q4_0 | UK | `ggml:f16:q4_0` | +0.49 | +0.61 | +0.00111 [+0.00027, +0.00196] | 0.005 | так |
| q4_0/q4_0 | EN | `ggml:q4_0:q4_0` | +165.32 | +165.61 | +0.00110 [-0.00225, +0.00436] | 0.02 | так |
| q4_0/q4_0 | UK | `ggml:q4_0:q4_0` | +174.77 | +174.98 | +0.00074 [-0.00150, +0.00311] | 0.02 | так |
| q8_0/q8_0 | EN | `ggml:q8_0:q8_0` | -0.02 | -0.02 | +0.00005 [-0.00064, +0.00074] | 0.005 | так |
| q8_0/q8_0 | UK | `ggml:q8_0:q8_0` | +0.32 | +0.34 | +0.00018 [-0.00055, +0.00097] | 0.005 | так |

### eurollm-1.7b

**Спроба 1 (схеми без обертання проти рядків двигуна за замовчуванням)** — engine `eurollm-1.7b.cpu.q8_0`, simulator `eurollm-1.7b.cpu.legacy32`; завершено: True; **НЕ пройдено**; max |δ| = 0.01788
двигун: llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U. Симулятор: tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U.

| конфігурація K/V | мова | схема симулятора | rel двигуна, % | rel симулятора, % | δ = ln ρ_sim − ln ρ_eng [95% CI] | τ | у межах |
|---|---|---|---|---|---|---|---|
| q4_0/f16 | EN | `ggml:q4_0:f16:norm` | +0.26 | +1.12 | +0.00851 [+0.00540, +0.01135] | 0.005 | **ні** |
| q4_0/f16 | UK | `ggml:q4_0:f16:norm` | +0.41 | +1.59 | +0.01175 [+0.00821, +0.01527] | 0.005 | **ні** |
| f16/q4_0 | EN | `ggml:f16:q4_0` | -0.04 | +0.14 | +0.00188 [+0.00048, +0.00321] | 0.005 | так |
| f16/q4_0 | UK | `ggml:f16:q4_0` | -0.11 | +0.13 | +0.00241 [+0.00080, +0.00404] | 0.005 | так |
| q4_0/q4_0 | EN | `ggml:q4_0:q4_0:norm` | +0.25 | +1.40 | +0.01141 [+0.00891, +0.01385] | 0.005 | **ні** |
| q4_0/q4_0 | UK | `ggml:q4_0:q4_0:norm` | +0.31 | +2.12 | +0.01788 [+0.01507, +0.02060] | 0.005 | **ні** |
| q8_0/q8_0 | EN | `ggml:q8_0:q8_0:norm` | +0.02 | -0.00 | -0.00028 [-0.00085, +0.00029] | 0.005 | так |
| q8_0/q8_0 | UK | `ggml:q8_0:q8_0:norm` | +0.06 | -0.01 | -0.00078 [-0.00123, -0.00035] | 0.005 | так |

**Спроба 2, плече H (схеми `hada` проти рядків двигуна за замовчуванням) — вирішує** — engine `eurollm-1.7b.cpu.q8_0`, simulator `eurollm-1.7b.cpu.legacy32.hada`; завершено: True; **пройдено**; max |δ| = 0.00130
двигун: llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U. Симулятор: tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U.

| конфігурація K/V | мова | схема симулятора | rel двигуна, % | rel симулятора, % | δ = ln ρ_sim − ln ρ_eng [95% CI] | τ | у межах |
|---|---|---|---|---|---|---|---|
| q4_0/f16 | EN | `ggml:q4_0:f16:hada:norm` | +0.26 | +0.25 | -0.00005 [-0.00201, +0.00182] | 0.005 | так |
| q4_0/f16 | UK | `ggml:q4_0:f16:hada:norm` | +0.41 | +0.54 | +0.00130 [-0.00010, +0.00269] | 0.005 | так |
| f16/q4_0 | EN | `ggml:f16:q4_0:hada` | -0.04 | +0.00 | +0.00049 [-0.00055, +0.00152] | 0.005 | так |
| f16/q4_0 | UK | `ggml:f16:q4_0:hada` | -0.11 | -0.06 | +0.00048 [-0.00052, +0.00146] | 0.005 | так |
| q4_0/q4_0 | EN | `ggml:q4_0:q4_0:hada:norm` | +0.25 | +0.29 | +0.00040 [-0.00141, +0.00212] | 0.005 | так |
| q4_0/q4_0 | UK | `ggml:q4_0:q4_0:hada:norm` | +0.31 | +0.31 | +0.00002 [-0.00168, +0.00165] | 0.005 | так |
| q8_0/q8_0 | EN | `ggml:q8_0:q8_0:hada:norm` | +0.02 | -0.01 | -0.00034 [-0.00087, +0.00021] | 0.005 | так |
| q8_0/q8_0 | UK | `ggml:q8_0:q8_0:hada:norm` | +0.06 | -0.01 | -0.00075 [-0.00114, -0.00036] | 0.005 | так |

**Спроба 2, плече P (схеми без обертання проти двигуна з `LLAMA_ATTN_ROT_DISABLE=1`) — повідомляється** — engine `eurollm-1.7b.cpu.q8_0.norot`, simulator `eurollm-1.7b.cpu.legacy32`; завершено: True; **пройдено**; max |δ| = 0.00193
двигун: llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U. Симулятор: tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U.

| конфігурація K/V | мова | схема симулятора | rel двигуна, % | rel симулятора, % | δ = ln ρ_sim − ln ρ_eng [95% CI] | τ | у межах |
|---|---|---|---|---|---|---|---|
| q4_0/f16 | EN | `ggml:q4_0:f16:norm` | +1.18 | +1.12 | -0.00063 [-0.00212, +0.00078] | 0.005 | так |
| q4_0/f16 | UK | `ggml:q4_0:f16:norm` | +1.79 | +1.59 | -0.00193 [-0.00339, -0.00042] | 0.005 | так |
| f16/q4_0 | EN | `ggml:f16:q4_0` | +0.31 | +0.14 | -0.00163 [-0.00256, -0.00064] | 0.005 | так |
| f16/q4_0 | UK | `ggml:f16:q4_0` | +0.15 | +0.13 | -0.00018 [-0.00104, +0.00071] | 0.005 | так |
| q4_0/q4_0 | EN | `ggml:q4_0:q4_0:norm` | +1.55 | +1.40 | -0.00146 [-0.00399, +0.00102] | 0.005 | так |
| q4_0/q4_0 | UK | `ggml:q4_0:q4_0:norm` | +2.00 | +2.12 | +0.00116 [-0.00109, +0.00349] | 0.005 | так |
| q8_0/q8_0 | EN | `ggml:q8_0:q8_0:norm` | -0.00 | -0.00 | -0.00003 [-0.00046, +0.00040] | 0.005 | так |
| q8_0/q8_0 | UK | `ggml:q8_0:q8_0:norm` | +0.01 | -0.01 | -0.00022 [-0.00064, +0.00020] | 0.005 | так |

Підсумок: спроба 1 — **False**; спроба 2 (плече H, обидві моделі) — **True**; плече P (повідомляється) — **True**.

## Абляції (симулятор, `legacy32`, CPU; rel у %, R у п.п.; 95% CI — парний bootstrap за вікнами)

| модель | id: схема | rel EN [CI] | rel UK [CI] | R [CI] | статус | позначка (ворота) | рушій; бекенд; ваги; режим; пристрій (правило 2) |
|---|---|---|---|---|---|---|---|
| qwen2.5-0.5b | A: `ggml:q4_0:f16` | +42.41 [+37.20, +48.30] | +70.49 [+67.42, +73.66] | +28.08 [+22.14, +33.56] | collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | B: `ggml:q4_0:f16:rot` | +49.75 [+41.53, +58.96] | +125.78 [+103.45, +150.57] | +76.03 [+49.84, +103.58] | collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | C_S2: `KV8:S2` | +150.13 [+141.07, +159.54] | +159.74 [+144.78, +177.94] | +9.61 [-7.87, +31.36] | collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | C_S3: `KV8:S3` | +147.66 [+136.69, +159.28] | +183.50 [+165.55, +202.27] | +35.84 [+15.62, +56.62] | collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | D: `ggml:q4_0:f16:prerope` | +33.35 [+29.01, +38.24] | +73.10 [+69.74, +76.48] | +39.75 [+34.43, +44.84] | collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | E_V: `ggml:f16:q4_0` | +0.23 [+0.11, +0.36] | +0.67 [+0.54, +0.81] | +0.44 [+0.25, +0.63] | no_collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | E_KV: `ggml:q4_0:q4_0` | +47.49 [+41.74, +54.02] | +73.27 [+69.99, +76.65] | +25.78 [+19.17, +31.73] | collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | E_8: `ggml:q8_0:q8_0` | +0.86 [+0.56, +1.19] | +2.71 [+2.28, +3.16] | +1.85 [+1.35, +2.35] | no_collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | E_K8: `ggml:q8_0:f16` | +0.87 [+0.56, +1.20] | +2.71 [+2.28, +3.15] | +1.84 [+1.35, +2.33] | no_collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | F: `cmp:uint4:f16` | +50.78 [+41.47, +60.70] | +110.11 [+97.56, +124.38] | +59.33 [+46.07, +72.98] | collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | B_h: `ggml:q4_0:f16:hada` | +46.68 [+39.83, +53.97] | +122.46 [+103.37, +144.37] | +75.78 [+54.39, +99.84] | collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | E_V_h: `ggml:f16:q4_0:hada` | -0.01 [-0.10, +0.07] | +0.25 [+0.18, +0.33] | +0.27 [+0.16, +0.38] | no_collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | E_KV_h: `ggml:q4_0:q4_0:hada` | +45.34 [+38.76, +52.28] | +122.24 [+103.26, +143.77] | +76.90 [+55.55, +100.73] | collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | E_8_h: `ggml:q8_0:q8_0:hada` | +0.45 [+0.25, +0.68] | +2.47 [+2.08, +2.90] | +2.02 [+1.56, +2.49] | no_collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-0.5b | E_K8_h: `ggml:q8_0:f16:hada` | +0.44 [+0.24, +0.67] | +2.48 [+2.09, +2.90] | +2.04 [+1.59, +2.50] | no_collapse | W1 not run (no llama.cpp data in T53) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | A: `ggml:q4_0:f16` | +165.53 [+156.95, +173.93] | +174.80 [+167.25, +182.67] | +9.27 [+0.08, +18.01] | collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | B: `ggml:q4_0:f16:rot` | +151.91 [+140.77, +163.10] | +183.06 [+176.36, +189.64] | +31.15 [+18.74, +43.11] | collapse | simulator only (randomized rotation of S3, no engine counterpart) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | C_S2: `KV8:S2` | +166.08 [+156.31, +176.33] | +207.06 [+199.02, +214.97] | +40.98 [+31.25, +50.50] | collapse | simulator only (ternary K quantizer S2, no engine counterpart) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | C_S3: `KV8:S3` | +223.88 [+210.70, +237.10] | +271.50 [+260.94, +282.74] | +47.62 [+33.06, +62.22] | collapse | simulator only (randomized rotation of S3, no engine counterpart) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | D: `ggml:q4_0:f16:prerope` | +167.65 [+158.39, +176.74] | +177.38 [+169.99, +185.05] | +9.74 [-0.09, +18.92] | collapse | arm P passed (validates the q4_0 primitive; no engine twin of this scheme) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | E_V: `ggml:f16:q4_0` | +0.28 [+0.14, +0.46] | +0.61 [+0.44, +0.78] | +0.32 [+0.08, +0.56] | no_collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | E_KV: `ggml:q4_0:q4_0` | +165.61 [+156.86, +174.11] | +174.98 [+167.49, +182.73] | +9.37 [+0.13, +18.03] | collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | E_8: `ggml:q8_0:q8_0` | -0.02 [-0.11, +0.08] | +0.34 [+0.21, +0.46] | +0.35 [+0.19, +0.51] | no_collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | E_K8: `ggml:q8_0:f16` | -0.00 [-0.10, +0.09] | +0.34 [+0.21, +0.46] | +0.34 [+0.18, +0.50] | no_collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | F: `cmp:uint4:f16` | +106.07 [+99.94, +112.48] | +119.43 [+113.36, +126.15] | +13.36 [+5.86, +21.15] | collapse | arm P passed (validates the q4_0 primitive; no engine twin of this scheme) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| qwen2.5-1.5b | B_h: `ggml:q4_0:f16:hada` | +139.34 [+130.43, +148.04] | +179.45 [+172.66, +186.16] | +40.12 [+29.09, +50.39] | collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: AMD EPYC 7B12 |
| qwen2.5-1.5b | E_V_h: `ggml:f16:q4_0:hada` | +0.08 [-0.02, +0.18] | +0.33 [+0.17, +0.51] | +0.26 [+0.07, +0.44] | no_collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: AMD EPYC 7B12 |
| qwen2.5-1.5b | E_KV_h: `ggml:q4_0:q4_0:hada` | +140.97 [+131.75, +149.96] | +180.33 [+173.84, +186.77] | +39.36 [+28.39, +49.89] | collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: AMD EPYC 7B12 |
| qwen2.5-1.5b | E_8_h: `ggml:q8_0:q8_0:hada` | +0.03 [-0.06, +0.11] | +0.34 [+0.21, +0.47] | +0.31 [+0.15, +0.48] | no_collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: AMD EPYC 7B12 |
| qwen2.5-1.5b | E_K8_h: `ggml:q8_0:f16:hada` | +0.03 [-0.06, +0.11] | +0.34 [+0.21, +0.48] | +0.31 [+0.14, +0.49] | no_collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: AMD EPYC 7B12 |
| eurollm-1.7b | A: `ggml:q4_0:f16:norm` | +1.12 [+0.85, +1.37] | +1.59 [+1.24, +1.94] | +0.48 [+0.05, +0.90] | no_collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | B: `ggml:q4_0:f16:rot` | +0.25 [+0.11, +0.39] | +0.44 [+0.26, +0.61] | +0.19 [-0.04, +0.41] | no_collapse | simulator only (randomized rotation of S3, no engine counterpart) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | C_S2: `KV8:S2` | +62.46 [+58.02, +66.99] | +109.68 [+102.89, +116.60] | +47.22 [+40.47, +53.98] | collapse | simulator only (ternary K quantizer S2, no engine counterpart) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | C_S3: `KV8:S3` | +15.89 [+14.27, +17.60] | +31.65 [+29.12, +34.24] | +15.76 [+13.34, +18.26] | collapse | simulator only (randomized rotation of S3, no engine counterpart) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | D: `ggml:q4_0:f16:prerope:norm` | +0.97 [+0.64, +1.27] | +1.80 [+1.48, +2.12] | +0.83 [+0.45, +1.20] | no_collapse | arm P passed (validates the q4_0 primitive; no engine twin of this scheme) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | E_V: `ggml:f16:q4_0` | +0.14 [+0.07, +0.21] | +0.13 [+0.02, +0.25] | -0.02 [-0.14, +0.12] | no_collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | E_KV: `ggml:q4_0:q4_0:norm` | +1.40 [+1.17, +1.63] | +2.12 [+1.79, +2.43] | +0.72 [+0.27, +1.14] | no_collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | E_8: `ggml:q8_0:q8_0:norm` | -0.00 [-0.02, +0.02] | -0.01 [-0.04, +0.01] | -0.01 [-0.04, +0.02] | no_collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | E_K8: `ggml:q8_0:f16:norm` | +0.01 [-0.00, +0.03] | -0.01 [-0.02, +0.01] | -0.02 [-0.04, +0.00] | no_collapse | arm P passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | F: `cmp:uint4:f16:norm` | +0.79 [+0.61, +0.98] | +0.82 [+0.51, +1.11] | +0.02 [-0.34, +0.37] | no_collapse | arm P passed (validates the q4_0 primitive; no engine twin of this scheme) | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | B_h: `ggml:q4_0:f16:hada:norm` | +0.25 [+0.08, +0.43] | +0.54 [+0.36, +0.72] | +0.28 [+0.07, +0.50] | no_collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | E_V_h: `ggml:f16:q4_0:hada` | +0.00 [-0.08, +0.08] | -0.06 [-0.15, +0.03] | -0.07 [-0.19, +0.06] | no_collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | E_KV_h: `ggml:q4_0:q4_0:hada:norm` | +0.29 [+0.12, +0.46] | +0.31 [+0.13, +0.49] | +0.02 [-0.24, +0.26] | no_collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | E_8_h: `ggml:q8_0:q8_0:hada:norm` | -0.01 [-0.02, -0.00] | -0.01 [-0.02, -0.00] | -0.00 [-0.01, +0.01] | no_collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b | E_K8_h: `ggml:q8_0:f16:hada:norm` | +0.00 [-0.01, +0.01] | -0.00 [-0.01, +0.00] | -0.01 [-0.02, +0.01] | no_collapse | arm H passed | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |

## Двигун: обертання ввімкнене (T53) і вимкнене (`LLAMA_ATTN_ROT_DISABLE=1`), той самий пристрій і ваги

| модель | K/V | rel EN, % (on → off) | rel UK, % (on → off) | R, п.п. (on → off) | off/on, EN | off/on, UK | рушій; бекенд; ваги; режим; пристрій (обидва набори; off — з `LLAMA_ATTN_ROT_DISABLE=1`) |
|---|---|---|---|---|---|---|---|
| qwen2.5-1.5b (`qwen2.5-1.5b.cpu.q8_0`) | q4_0/f16 | +138.07 [+129.38, +146.60] → +165.60 [+156.91, +174.13] | +178.81 → +174.50 | +40.74 → +8.90 | 1.20 | 0.98 | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| qwen2.5-1.5b (`qwen2.5-1.5b.cpu.q8_0`) | f16/q4_0 | -0.00 [-0.11, +0.10] → +0.13 [-0.03, +0.29] | +0.22 → +0.49 | +0.22 → +0.37 | — | — | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| qwen2.5-1.5b (`qwen2.5-1.5b.cpu.q8_0`) | q4_0/q4_0 | +138.95 [+130.22, +147.54] → +165.32 [+156.73, +173.75] | +178.53 → +174.77 | +39.58 → +9.45 | 1.19 | 0.98 | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| qwen2.5-1.5b (`qwen2.5-1.5b.cpu.q8_0`) | q8_0/q8_0 | +0.03 [-0.06, +0.13] → -0.02 [-0.12, +0.08] | +0.27 → +0.32 | +0.24 → +0.34 | — | — | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b (`eurollm-1.7b.cpu.q8_0`) | q4_0/f16 | +0.26 [+0.08, +0.45] → +1.18 [+0.91, +1.43] | +0.41 → +1.79 | +0.15 → +0.61 | — | — | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b (`eurollm-1.7b.cpu.q8_0`) | f16/q4_0 | -0.04 [-0.16, +0.08] → +0.31 [+0.19, +0.42] | -0.11 → +0.15 | -0.07 → -0.16 | — | — | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b (`eurollm-1.7b.cpu.q8_0`) | q4_0/q4_0 | +0.25 [+0.11, +0.40] → +1.55 [+1.30, +1.80] | +0.31 → +2.00 | +0.06 → +0.45 | — | — | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-1.7b (`eurollm-1.7b.cpu.q8_0`) | q8_0/q8_0 | +0.02 [-0.03, +0.08] → -0.00 [-0.05, +0.05] | +0.06 → +0.01 | +0.04 → +0.01 | — | — | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |

Збіг бази `f16/f16` (без квантизованого кешу) між наборами on і off: qwen2.5-1.5b: EN max |ΔNLL вікна| = 0, lp ідентичні = True, UK max |ΔNLL вікна| = 0, lp ідентичні = True; eurollm-1.7b: EN max |ΔNLL вікна| = 0, lp ідентичні = True, UK max |ΔNLL вікна| = 0, lp ідентичні = True

## Правила

- **M1 qwen2.5-1.5b:** refuted (A: collapse, B: collapse; rel_EN(B)/rel_EN(A) = 0.92; rel_UK(B)/rel_UK(A) = 1.05; позначка: attempt 1 FAILED; arm H passed; arm P passed)
- **M1 qwen2.5-0.5b:** refuted (A: collapse, B: collapse; rel_EN(B)/rel_EN(A) = 1.17; rel_UK(B)/rel_UK(A) = 1.78; позначка: W1 not run (no llama.cpp data in T53))
- **M1h qwen2.5-1.5b:** refuted (A: collapse, B′: collapse; rel_EN(B)/rel_EN(A) = 0.84; rel_UK(B)/rel_UK(A) = 1.03; позначка: attempt 1 FAILED; arm H passed; arm P passed)
- **M1h qwen2.5-0.5b:** refuted (A: collapse, B′: collapse; rel_EN(B)/rel_EN(A) = 1.10; rel_UK(B)/rel_UK(A) = 1.74; позначка: W1 not run (no llama.cpp data in T53))
- **M2:** refuted (з рядками survey) / confirmed (без них); коміт survey `8a9c1c36`
- **M3 (описово):** 103 рядків, Spearman +0.777 [+0.662, +0.847]

### Рядки M2

| модель | роль | конфігурація | набір | rel EN, % | rel UK, % | статус | рушій; бекенд; ваги; режим; пристрій |
|---|---|---|---|---|---|---|---|
| qwen2.5-1.5b | engine | q4_0/f16 | `qwen2.5-1.5b.cpu.q8_0` | +138.07 | +178.81 | collapse | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| qwen2.5-1.5b | engine | q4_0/f16 | `qwen2.5-1.5b.cpu.f16` | +139.28 | +179.40 | collapse | llama.cpp 7b923e6, FA=1; cpu; ваги F16; engine fp32 activations; CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| eurollm-1.7b | engine | q4_0/f16 | `eurollm-1.7b.cpu.q8_0` | +0.26 | +0.41 | no_collapse | llama.cpp 7b923e6, FA=1; cpu; ваги Q8_0; engine fp32 activations; CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| gemma-2-9b-it | engine | q4_0/f16 | `gemma-2-9b-it.cuda.q8_0` | +0.04 | +0.05 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| mamaylm-gemma-2-9b-it-v0.1 | engine | q4_0/f16 | `mamaylm-gemma-2-9b-it-v0.1.cuda.q8_0` | -0.04 | +0.13 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| bggpt-gemma-2-9b-it-v1.0 | engine | q4_0/f16 | `bggpt-gemma-2-9b-it-v1.0.cuda.q8_0` | -0.01 | +0.01 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| qwen2.5-1.5b | simulator | ggml:q4_0:f16:hada | `qwen2.5-1.5b.cpu.legacy32.hada` | +139.34 | +179.45 | collapse | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: AMD EPYC 7B12 |
| eurollm-1.7b | simulator | ggml:q4_0:f16:hada | `eurollm-1.7b.cpu.legacy32.hada` | +0.25 | +0.54 | no_collapse | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
| eurollm-9b-instruct | survey | q4_0/f16 | `eurollm-9b-instruct.cuda.q8_0` | +0.12 | +0.20 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| gemma-3-12b-it | survey | q4_0/f16 | `gemma-3-12b-it.cuda.q8_0` | -0.38 | -0.43 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| llama-3.1-8b | survey | q4_0/f16 | `llama-3.1-8b.cuda.q8_0` | +0.19 | +0.51 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| mamaylm-gemma-3-12b-it-v1.0 | survey | q4_0/f16 | `mamaylm-gemma-3-12b-it-v1.0.cuda.q8_0` | -0.08 | +0.29 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| mistral-7b-v0.3 | survey | q4_0/f16 | `mistral-7b-v0.3.cuda.q8_0` | +0.09 | +0.35 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| olmo-2-1124-7b | survey | q4_0/f16 | `olmo-2-1124-7b.cuda.q8_0` | +0.07 | +0.13 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| qwen3-8b-base-nobos | survey | q4_0/f16 | `qwen3-8b-base-nobos.cuda.q8_0` | +0.56 | +1.56 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| qwen3-8b-base | survey | q4_0/f16 | `qwen3-8b-base.cuda.q8_0` | +0.67 | +2.99 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| spectra-floatlm-1.5b | survey | q4_0/f16 | `spectra-floatlm-1.5b.cpu-avx2-kaggle.q8_0` | +0.13 | +0.58 | no_collapse | llama.cpp 7b923e6, FA=1; cpu-avx2-kaggle; ваги Q8_0; engine fp32 activations; CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| spectra-floatlm-1.5b | survey | q4_0/f16 | `spectra-floatlm-1.5b.cuda.q8_0` | +0.19 | +0.67 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| spectra-floatlm-2.4b | survey | q4_0/f16 | `spectra-floatlm-2.4b.cuda.q8_0` | +0.15 | +0.52 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| spectra-trilm-1.5b | survey | q4_0/f16 | `spectra-trilm-1.5b.cpu-avx2-kaggle.q8_0` | +0.06 | +0.13 | no_collapse | llama.cpp 7b923e6, FA=1; cpu-avx2-kaggle; ваги Q8_0; engine fp32 activations; CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| spectra-trilm-1.5b | survey | q4_0/f16 | `spectra-trilm-1.5b.cuda.q8_0` | +0.06 | +0.07 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| spectra-trilm-2.4b | survey | q4_0/f16 | `spectra-trilm-2.4b.cuda.q8_0` | +0.08 | +0.11 | no_collapse | llama.cpp 7b923e6, FA=1; cuda; ваги Q8_0; engine fp32 activations; CUDA0 (ngl 999); host Intel(R) Xeon(R) CPU @ 2.00GHz |
| qwen2.5-1.5b | simulator_plain | ggml:q4_0:f16 (no rotation) | `qwen2.5-1.5b.cpu.legacy32` | +165.53 | +174.80 | collapse | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); Kaggle CPU: Intel(R) Xeon(R) CPU @ 2.20GHz |
| eurollm-1.7b | simulator_plain | ggml:q4_0:f16 (no rotation) | `eurollm-1.7b.cpu.legacy32` | +1.12 | +1.59 | no_collapse | tenzo.kv HFRunner (fake-quantization); cpu; ваги bf16-valued Linear weights, upcast per layer; legacy32 (fp32 activations); laptop CPU: 12th Gen Intel(R) Core(TM) i3-1215U |
