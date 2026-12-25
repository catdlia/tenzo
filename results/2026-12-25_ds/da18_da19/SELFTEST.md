# D-A18 / D-A19 CPU selftest (synthetic windows, no downloads, no GPU)

Command:
```
python3 scripts/bits_da18_da19.py selftest
```
Output (exit code 0):
```
Running as unit: run-p409590-i404501.scope; invocation ID: 3330c3a3718b4c2f94c8d8caf0b12178
selftest a18_gates_pass: ok []
selftest a18_summary_both_pretrained: ok на 9B спад є і проти pretrained бази
selftest a18_all_podeshevshala: ok 
selftest a18_different_gpu_caught: ok ['different GPU/versions/card: ["((\'NVIDIA A100\',), \'NVIDIA A100\', \'2.8\', \'4.57\')", "((\'NVIDIA L4\',), \'NVIDIA L4\', \'2.8\', \'4.57\')"]']
selftest a18_token_mismatch_caught: ok ['tokens differ mamaylm-9b vs pretrained ntrex ukr']
selftest a18_nll_gate_caught: ok ['NLL gate: mamaylm-9b ukr not lower than instruct']
selftest a18_eager_gate_caught: ok ['eager gate instruct: 0.01']
selftest a18_l40s_disagreement_reported: ok 
selftest a19_gates_pass: ok []
selftest a19_stable_rule: ok стійко до обертання
selftest a19_wrong_rot_pre_caught: ok ['bielik-7b rot1 meta has rot_pre=0 rot_seed=0 (need 1, 0)']
selftest a19_not_repeated_names_rotation: ok не повторено (ntrex: не повторено: обертання 2 на ntrex; wmt24pp: не повторено: обертання 2 на wmt24pp)
selftest a19_rot_pre_seed_in_meta: ok 
selftest RESULT: PASS (13/13 checks)
```
