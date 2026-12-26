# D-A17: діагностика червоного запобіжника bf16/legacy32

CPU-перевірка на маленькій Gemma-2 (`scripts/bits_da17.py selftest`-модель, 2 шари, head_dim 32, sliding_window=16, attn/final softcap, чергування sliding/full layers). Числа 9B на A100 не відтворюються без картки/ваг.

| Перевірка | Результат | Деталі |
|---|---|---|
| `guard_ratios_tiny_gemma2_pass` | PASS | {'u16': 0.994, 'u8': 0.9964} |
| `guard_same_tokens_positions_both_regimes` | PASS | calls=4 shape=(2, 64) regimes=['bf16', 'legacy32'] |
| `guard_quantizer_receives_fp32_both_regimes` | PASS | hook calls=8 dtypes=[('torch.float32', 'torch.float32')] |
| `uquantizer_fp32_then_cast_bf16` | PASS | torch.bfloat16 |
| `fp_reference_row_is_same_regime_unquantized` | PASS |  |
| `enter_legacy32_matches_fresh_legacy32_hidden` | PASS | maxdiff=0.00e+00 |
| `enter_legacy32_matches_fresh_legacy32_kl` | PASS | maxdiff=0.00e+00 |
| `exit_legacy32_restores_bf16_exact` | PASS | maxdiff=0.00e+00 |
| `bf16_differs_from_legacy32_expected` | PASS | maxdiff=3.43e-02 |
| `bf16_prefill_fp_parity` | PASS | max_abs_diff=0.00e+00 |
| `bf16_prefill_kl_u16_with_cache` | PASS | max=0.00e+00 |
| `bf16_prefill_kl_u8_with_cache` | PASS | max=0.00e+00 |
| `bf16_no_cache_equals_dynamic_cache_prefill` | PASS | maxdiff=0.00e+00 |

Підсумок: **PASS (13/13)**.

Висновок: у коді не знайдено вади, яка б пояснювала відношення 0.40/1.73 на gemma-2-9b-it; усі перелічені умови виконано, `enter_legacy32` біт-у-біт відтворює свіжий legacy32, квантизатор отримує fp32 в обох режимах, fp-еталон — того самого режиму. Тому за планом це означає, що гейт справді червоний і D-A17 лишається «не виміряно».
