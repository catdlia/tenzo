# Selftest (da20)

Command: `python3 scripts/bits_da20.py selftest`

Output (exit code 0):
```
Running as unit: run-p877931-i874451.scope; invocation ID: ec26e174535d4f45a70b6769a6abeb1e
selftest rule_not_repeated_first: ok 
selftest rule_repeated_three_conditions: ok 
selftest rule_el_same_text_not_positive: ok 
selftest rule_el_per_token_not_positive: ok 
selftest rule_pl_not_positive: ok 
selftest gate_nll_equal_fails_no_numbers: ok ['NLL gate: PLLuM pol not lower than base pol']
selftest synthetic_gates_pass: ok []
selftest synthetic_repeated: ok повторено
selftest synthetic_token_bonus_positive: ok 0.20751874963942188
selftest split_gate_caught: ok ['krikri-8b: split is not true']
selftest peak_gate_caught: ok ['krikri-8b: missing per-GPU peak_memory_allocated cuda:0/cuda:1']
selftest krikri_wmt_ids_committed: ok 
selftest measure_meta_fields: ok {'split': False, 'gpu_names': ['cpu'], 'peak_memory_target_window': 'ntrex_eng_0', 'peak_memory_allocated': {}}
selftest RESULT: PASS (13/13 checks)
```
