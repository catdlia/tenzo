# D-A17 CPU selftest (tiny random models, no downloads, no GPU)

Command:
```
PYTHONPATH=/tmp/opencode/pylibs python3 scripts/bits_da17.py selftest
```
(`sacrebleu 2.6.0` was installed for this test into `/tmp/opencode/pylibs`; the cloud run needs `sacrebleu` in its Python environment. The script prints the chrF++ signature: `chrF++ (sacrebleu 2.6.0, word_order=2, beta=2)`.)

Output (exit code 0):
```
Running as unit: run-p398586-i409952.scope; invocation ID: 516661ef61b946248e9bc5db970ad438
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
selftest fp_generate_parity_mistral: ok diff=0
selftest fp_generate_parity_gemma2: ok diff=0
selftest fp_generate_parity_llama_legacy32: ok diff=0
selftest analyze_synthetic_gates: ok 
selftest analyze_synthetic_verdict: ok {'u16': 'повторено на завданні', 'u8': 'повторено на завданні'}
selftest power_synthetic: ok p=1.00
selftest RESULT: PASS (28/28 checks)
```
