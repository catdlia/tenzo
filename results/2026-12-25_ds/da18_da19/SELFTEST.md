# D-A18 / D-A19 CPU selftest (synthetic windows, no downloads, no GPU)

Command:
```
python3 scripts/bits_da18_da19.py selftest
```
Output (exit code 0):
```
Running as unit: run-p447065-i444618.scope; invocation ID: ab49a7bf90404c66a4b3bc52b20145a3
selftest a18_gates_pass: ok []
selftest a18_summary_both_pretrained: ok на 9B спад є і проти pretrained бази
selftest a18_all_podeshevshala: ok 
selftest a18_different_gpu_caught: ok ['different GPU/versions/card: ["((\'NVIDIA A100\',), \'NVIDIA A100\', \'2.8\', \'4.57\')", "((\'NVIDIA L4\',), \'NVIDIA L4\', \'2.8\', \'4.57\')"]']
selftest a18_token_mismatch_caught: ok ['tokens differ mamaylm-9b vs base ntrex ukr']
selftest a18_nll_gate_caught: ok ['NLL gate: mamaylm-9b ukr not lower than instruct']
selftest a18_eager_gate_caught: ok ['eager gate instruct: 0.01']
selftest a18_l40s_disagreement_reported: ok 
selftest a19_gates_pass: ok []
selftest a19_stable_rule: ok стійко до обертання
selftest a19_wrong_rot_pre_caught: ok ['bielik-7b rot1 meta has rotation (0, 0) (need (1, 0))']
selftest a19_not_repeated_names_rotation: ok не повторено (ntrex: не повторено: обертання 2 на ntrex; wmt24pp: не повторено: обертання 2 на wmt24pp)
selftest a19_rot_pre_seed_in_meta: ok 
selftest rot_pre_0_orthogonal: ok 
selftest rot_pre_1_orthogonal: ok 
selftest rot_pre_2_orthogonal: ok 
selftest rot_pre_matrices_distinct: ok 
selftest real_compact_windows_load: ok ['fp', 'u8', 'u11', 'u16', 'u23']
selftest real_compact_variant_a_values: ok (14055, 41.428969421000005, 54.339488728)
selftest real_meta_runs_eager_read: ok 0.00022560092786960695
selftest real_meta_rot_from_args: ok (0, 0)
selftest real_meta_runs_eager_corrupt_caught: ok 
selftest d16_batch_schemes_for_rows5: ok 
selftest d16_scheme_batches_rows5_total: ok 
selftest d16_scheme_batches_rows1: ok 
selftest compact_variant_a_only: ok ([1.0], [-20.0])
selftest raw_csv_keeps_fp: ok ['fp', 'u11', 'u16', 'u23', 'u32', 'u64', 'u8']
selftest a18_missing_model_clean_gate: ok 
selftest a19_missing_language_caught: ok ['missing language deu bielik-7b/0/ntrex']
selftest a19_different_tokens_caught: ok ['tokens differ leolm-7b/2/ntrex/pol']
selftest a19_l40s_rejected_for_7b: ok ['7B D-A19 requires exact NVIDIA L4 for all rotations: ["(\'NVIDIA L4\',)", "(\'NVIDIA L40S\',)"]']
selftest RESULT: PASS (31/31 checks)
```
