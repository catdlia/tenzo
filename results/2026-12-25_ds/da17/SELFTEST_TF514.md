# Selftest under transformers 5.14.1 (cloud environment)

Command: `PYTHONPATH=/tmp/opencode/tf514:/tmp/opencode/pylibs python3 scripts/bits_da17.py selftest`

Output (exit code 0):
```
Running as unit: run-p881256-i874764.scope; invocation ID: 88369ca3fc8546e4a671aac0bb7aed92
selftest newline_token_multi: ok 
selftest chrf_stats_matches_sacrebleu: ok 62.008215 vs 62.008215 (chrF++ (sacrebleu 2.6.0, word_order=2, beta=2))
selftest chrF_gate_good: ok 
selftest chrF_gate_corrupted: ok 
selftest wrong_script_bg_cyrillic: ok 
selftest wrong_script_latin_caught: ok 
selftest refusal_caught: ok 
selftest gate_cell_counters_corrupt: ok truncated 100% caught
selftest verdict_repeat: ok 
selftest verdict_harm_gate: ok 
selftest verdict_not_repeated: ok 
selftest verdict_harm_gate_only_before_not_repeated: ok 
selftest verdict_tiny_positive_with_harm_is_not_repeated: ok 

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:00<00:00, 1261.82it/s]

Loading weights:   0%|          | 0/21 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 21/21 [00:00<00:00, 17294.40it/s]
selftest prefill_kl_u16: ok max=0.00e+00
selftest prefill_kl_u16_corrupt_caught: ok max=3.31e-04
selftest no_double_quant_u16: ok prefix_ok=True calls=4/4
selftest double_quant_detectable_u16: ok 
selftest prefill_kl_u8: ok max=0.00e+00
selftest prefill_kl_u8_corrupt_caught: ok max=3.31e-04
selftest no_double_quant_u8: ok prefix_ok=True calls=4/4
selftest double_quant_detectable_u8: ok 
selftest fp_generate_parity: ok ours=[[29, 29, 29, 51, 40, 61, 46, 61, 46, 61], [20, 29, 29, 29, 29, 29, 52, 43, 43, 43]] ref=[[29, 29, 29, 51, 40, 61, 46, 61, 46, 61], [20, 29, 29, 29, 29, 29, 52, 43, 43, 43]]
selftest fp_parity_corrupt_caught: ok 
selftest truncated_counter: ok max
selftest sentence_hash_gate: ok 

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:00<00:00, 1649.35it/s]

Loading weights:   0%|          | 0/21 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 21/21 [00:00<00:00, 9680.23it/s]
selftest fp_generate_parity_mistral: ok diff=0
selftest no_double_quant_mistral_longer_than_window: ok prefix_diff=0.00e+00
selftest prefill_kl_mistral_longer_than_window: ok max=0.00e+00
selftest fp_parity_mistral_longer_than_window: ok diff=0

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:00<00:00, 1507.12it/s]

Loading weights:   0%|          | 0/24 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 24/24 [00:00<00:00, 12195.70it/s]
selftest fp_generate_parity_gemma2: ok diff=0
selftest no_double_quant_gemma2_longer_than_window: ok prefix_diff=0.00e+00
selftest prefill_kl_gemma2_longer_than_window: ok max=0.00e+00
selftest fp_parity_gemma2_longer_than_window: ok diff=0
[transformers] Unrecognized keys in `rope_parameters` for 'rope_type'='default': {'sliding_attention', 'full_attention'}
[transformers] Unrecognized keys in `rope_parameters` for 'rope_type'='default': {'sliding_attention', 'full_attention'}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:00<00:00, 1342.61it/s]
[transformers] Unrecognized keys in `rope_parameters` for 'rope_type'='default': {'sliding_attention', 'full_attention'}
[transformers] Unrecognized keys in `rope_parameters` for 'rope_type'='default': {'sliding_attention', 'full_attention'}

Loading weights:   0%|          | 0/28 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 28/28 [00:00<00:00, 12996.96it/s]
selftest fp_generate_parity_gemma3: ok diff=0

Loading weights:   0%|          | 0/21 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 21/21 [00:00<00:00, 15110.72it/s]
selftest stops_on_multichar_newline_token: ok [11]/newline

Loading weights:   0%|          | 0/21 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 21/21 [00:00<00:00, 10688.07it/s]
selftest fp_generate_parity_llama_legacy32: ok diff=0
selftest prefill_kl_reference_is_b1: ok batches=[1] max=0.00e+00

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:00<00:00, 1543.16it/s]

Loading weights:   0%|          | 0/21 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 21/21 [00:00<00:00, 10587.86it/s]
selftest bf16_dtype_llama: ok 
selftest bf16_fp_prefill_llama: ok max=0.00e+00
selftest bf16_prefill_kl_u16_llama: ok max=0.00e+00
selftest bf16_no_double_quant_u16_llama: ok prefix_diff=0.00e+00
selftest bf16_prefill_kl_u8_llama: ok max=0.00e+00
selftest bf16_no_double_quant_u8_llama: ok prefix_diff=0.00e+00
selftest bf16_fp_generate_parity_llama: ok diff=0
selftest bf16_batch_repro_llama: ok 
selftest bf16_vs_legacy32_ratio_llama: ok {'u16': 0.906, 'u8': 0.981}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:00<00:00, 1822.82it/s]

Loading weights:   0%|          | 0/21 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 21/21 [00:00<00:00, 10795.49it/s]
selftest bf16_dtype_mistral: ok 
selftest bf16_fp_prefill_mistral: ok max=0.00e+00
selftest bf16_prefill_kl_u16_mistral: ok max=0.00e+00
selftest bf16_no_double_quant_u16_mistral: ok prefix_diff=0.00e+00
selftest bf16_prefill_kl_u8_mistral: ok max=0.00e+00
selftest bf16_no_double_quant_u8_mistral: ok prefix_diff=0.00e+00
selftest bf16_fp_generate_parity_mistral: ok diff=0
selftest bf16_batch_repro_mistral: ok 
selftest bf16_vs_legacy32_ratio_mistral: ok {'u16': 0.906, 'u8': 0.981}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:00<00:00, 1566.21it/s]

Loading weights:   0%|          | 0/24 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 24/24 [00:00<00:00, 13603.15it/s]
selftest bf16_dtype_gemma2: ok 
selftest bf16_fp_prefill_gemma2: ok max=0.00e+00
selftest bf16_prefill_kl_u16_gemma2: ok max=0.00e+00
selftest bf16_no_double_quant_u16_gemma2: ok prefix_diff=0.00e+00
selftest bf16_prefill_kl_u8_gemma2: ok max=0.00e+00
selftest bf16_no_double_quant_u8_gemma2: ok prefix_diff=0.00e+00
selftest bf16_fp_generate_parity_gemma2: ok diff=0
selftest bf16_batch_repro_gemma2: ok 
selftest bf16_vs_legacy32_ratio_gemma2: ok {'u16': 0.909, 'u8': 1.016}
[transformers] Unrecognized keys in `rope_parameters` for 'rope_type'='default': {'sliding_attention', 'full_attention'}
[transformers] Unrecognized keys in `rope_parameters` for 'rope_type'='default': {'sliding_attention', 'full_attention'}

Writing model shards:   0%|          | 0/1 [00:00<?, ?it/s]
Writing model shards: 100%|██████████| 1/1 [00:00<00:00, 1589.96it/s]
[transformers] Unrecognized keys in `rope_parameters` for 'rope_type'='default': {'sliding_attention', 'full_attention'}
[transformers] Unrecognized keys in `rope_parameters` for 'rope_type'='default': {'sliding_attention', 'full_attention'}

Loading weights:   0%|          | 0/28 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 28/28 [00:00<00:00, 11371.08it/s]
selftest bf16_dtype_gemma3: ok 
selftest bf16_fp_prefill_gemma3: ok max=0.00e+00
selftest bf16_prefill_kl_u16_gemma3: ok max=0.00e+00
selftest bf16_no_double_quant_u16_gemma3: ok prefix_diff=0.00e+00
selftest bf16_prefill_kl_u8_gemma3: ok max=0.00e+00
selftest bf16_no_double_quant_u8_gemma3: ok prefix_diff=0.00e+00
selftest bf16_fp_generate_parity_gemma3: ok diff=0
selftest bf16_batch_repro_gemma3: ok 
selftest bf16_vs_legacy32_ratio_gemma3: ok {'u16': 1.01, 'u8': 1.109}
selftest batch_equals_single_and_reproducible_fp_u8: ok {'fp': (True, True), 'u8': (True, True)}
selftest analyze_synthetic_gates: ok 
selftest analyze_synthetic_verdict: ok {'u16': 'повторено на завданні', 'u8': 'повторено на завданні'}
selftest single_card_gate_corrupt_caught: ok ['different hardware: ["((\'A100\',), \'test\', \'test\')", "((\'cpu\',), \'test\', \'test\')"]']
selftest run_gate_meta_corrupt_caught: ok ['gate prefill_kl_u8 not passed']
selftest sentence_hash_meta_corrupt_caught: ok ['different sentence_set_sha256 for pol']
selftest power_synthetic_fp_u16_u8: ok {'u16': 1.0, 'u8': 0.5}
selftest RESULT: PASS (80/80 checks)
```
