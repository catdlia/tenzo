# P2 ARM Engine Quality Parity (`EN16` and `UK32`)

- **Bootstrap:** Paired window bootstrap (`10,000` replicates, `seed=0`).
- **Updated Primary Rule (`2026-12-17 23:33 EET`):** Rationale: `P0.5` `PPL4` demonstrated intrinsic `W1.58A8` per-window activation-rounding noise of `±0.5–1%` (identical amplitude in HF `bf16` and `bitnet.cpp` release), with zero SIMD/kernel defects. Verdict is **`відтворюється на ARM`** iff the `95%` paired-bootstrap CI of pooled `ARM / x86` **contains `1.0` AND lies within `[0.995, 1.005]`** for both modes (`int8_fused`, `ternary_rot + α`) on `EN16` and `UK32`, AND `ternary_rot+α / int8_fused` `95%` CIs overlap between ARM and x86.
- **Original Pre-Registered Rule (reported verbatim alongside):** Point pooled `ARM / x86 ∈ [0.999, 1.001]` for both modes on `EN16` and `UK32` AND overlapping `ternary_rot+α / int8_fused` `95%` CIs.

## 1. Per-Mode ARM vs x86 Comparison

| Eval Set | Mode | Windows | ARM PPL | x86 PPL | ARM / x86 [95% CI] | Max `|ΔNLL|` / tok | Updated Gate (`1.0∈CI⊆[0.995,1.005]`) | Original Gate (`[0.999,1.001]`) | Windows (`|ΔPPL%| > 0.2%`) |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| EN16 | `int8_fused` | 16 | `19.1286` | `19.1410` | `0.999353` [`0.997555`, `1.001182`] | `7.416e-01` (`w3:t10`) | **PASS** | **PASS** | w0(0.763%), w3(0.729%), w4(0.492%), w6(0.488%), w8(0.463%), w10(0.226%), w11(0.295%), w14(0.284%), w15(0.376%) |
| EN16 | `ternary_rot_alpha` | 16 | `19.8460` | `19.8389` | `1.000357` [`0.997542`, `1.003101`] | `3.144e+00` (`w6:t166`) | **PASS** | **PASS** | w0(0.642%), w1(0.955%), w3(0.261%), w4(0.291%), w5(0.838%), w6(0.988%), w7(0.216%), w8(0.439%), w11(0.665%), w13(0.713%), w14(0.869%) |
| UK32 | `int8_fused` | 32 | `118.5400` | `118.5568` | `0.999859` [`0.997899`, `1.001801`] | `1.488e+00` (`w3:t177`) | **PASS** | **PASS** | w0(0.726%), w2(0.890%), w3(0.675%), w4(1.368%), w5(0.498%), w6(0.514%), w9(0.214%), w10(1.103%), w11(0.458%), w12(0.511%), w15(0.261%), w16(0.296%), w17(0.515%), w19(0.860%), w20(0.731%), w22(1.081%), w23(0.528%), w24(0.333%), w25(0.252%), w26(0.680%), w30(0.385%) |
| UK32 | `ternary_rot_alpha` | 32 | `132.5696` | `132.3274` | `1.001830` [`0.997313`, `1.006148`] | `4.129e+00` (`w10:t399`) | **FAIL** | **FAIL** | w0(0.411%), w1(0.254%), w3(1.572%), w4(0.620%), w5(1.185%), w6(1.699%), w7(0.389%), w8(1.213%), w9(1.618%), w10(1.164%), w11(0.251%), w12(1.110%), w13(0.592%), w14(3.263%), w15(1.084%), w16(0.670%), w17(0.397%), w19(0.457%), w20(0.616%), w21(2.256%), w22(1.189%), w23(2.922%), w24(0.539%), w25(1.741%), w26(0.224%), w27(0.797%), w28(0.861%), w29(0.643%), w30(0.905%), w31(1.819%) |

## 2. `ternary_rot + α / int8_fused` Ratio (ARM vs x86)

| Eval Set | ARM Ratio [95% CI] | x86 Ratio [95% CI] | CIs Overlap | Verdict (Updated CI Rule) | Verdict (Original `[0.999, 1.001]` Rule) |
|---|---|---|---|---|---|
| EN16 | `1.0375` [`1.0265`, `1.0492`] | `1.0365` [`1.0256`, `1.0477`] | **True** | **відтворюється на ARM** | **відтворюється на ARM** |
| UK32 | `1.1184` [`1.1008`, `1.1361`] | `1.1162` [`1.0988`, `1.1333`] | **True** | **розходиться** | **розходиться** |

- **Overall P2 Verdict (Updated CI Rule: `1.0 ∈ CI ⊆ [0.995, 1.005]` & overlapping CIs):** **розходиться**
- **Overall P2 Verdict (Original `[0.999, 1.001]` Rule):** **розходиться**
