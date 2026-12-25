# D-A16 CPU selftest (tiny synthetic data and tiny random Llama model, no downloads, no GPU)

Command:
```
python3 scripts/bits_da16.py selftest
```
Output (exit code 0):
```
Running as unit: run-p407423-i404166.scope; invocation ID: d59413e3774f4232ba2aeccc32c11a90
selftest delta_interpolation: ok 0.000/0.500
selftest probe_decision_binary: ok 
selftest probe_decision_threshold: ok 
selftest prepare_exact_tokens: ok 
selftest prepare_disjoint_docs: ok 
selftest prepare_dedup_removed_overlap: ok {'checked': 3, 'removed': 1, 'dup_skipped': 0, 'removed_by_corpus': {'flores': 1}, 'final_overlap': {'flores': 0}, 'final_overlap_scanned_tokens': 200, 'separator_token': 0, 'separator_in_eval_ngrams': False, 'eval_ngrams': {'flores': 46}}
selftest prepare_eng_probe_prefix: ok 
selftest prepare_duplicate_skipped: ok 2
`torch_dtype` is deprecated! Use `dtype` instead!
selftest train_two_steps_finite: ok 2
selftest train_resume_deterministic: ok [5.541752099990845, 5.5483503341674805] vs [5.5483503341674805]
selftest train_latest_checkpoint_saved: ok 
selftest micro_batch_1_vs_2_equivalence: ok max_param_diff=3.73e-09
selftest seed_samples_distinct: ok 
selftest nll_gate_pass_and_fail: ok 0.950/0.995
selftest verdict_repeat: ok 
selftest verdict_not_repeated: ok 
selftest verdict_undetermined: ok 
selftest analyze_synthetic_gates_pass: ok []
selftest analyze_token_mismatch_caught: ok ['tokens differ UK-1 ntrex bul']
selftest analyze_gate_failure_no_numbers: ok 
selftest analyze_loss_finite_caught: ok 
selftest analyze_different_gpu_caught: ok 
selftest analyze_weights_prefix_w: ok []
selftest analyze_probe_gates_and_decision: ok 
selftest analyze_probe_gate_corrupt_no_numbers: ok 
selftest RESULT: PASS (25/25 checks)
```
