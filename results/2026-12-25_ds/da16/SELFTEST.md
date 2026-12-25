# D-A16 CPU selftest (tiny synthetic data and tiny random Llama model, no downloads, no GPU)

Command:
```
python3 scripts/bits_da16.py selftest
```
Output (exit code 0):
```
Running as unit: run-p402012-i403440.scope; invocation ID: 4ba51afc4bb44b4ea977eea625d8486f
selftest delta_interpolation: ok 0.000/0.500
selftest probe_decision_binary: ok 
selftest probe_decision_threshold: ok 
selftest prepare_exact_tokens: ok 
selftest prepare_disjoint_docs: ok 
selftest prepare_dedup_removed_overlap: ok {'checked': 3, 'removed': 1, 'removed_by_corpus': {'flores': 1}, 'final_overlap': {'flores': 0}, 'eval_ngrams': {'flores': 46}}
selftest prepare_eng_probe_prefix: ok 
`torch_dtype` is deprecated! Use `dtype` instead!
selftest train_two_steps_finite: ok 2
selftest train_resume_deterministic: ok [5.541752338409424, 5.5483503341674805] vs [5.5483503341674805]
selftest seed_samples_distinct: ok 
selftest nll_gate_pass_and_fail: ok 0.950/0.995
selftest verdict_repeat: ok 
selftest verdict_not_repeated: ok 
selftest verdict_undetermined: ok 
selftest analyze_synthetic_gates_pass: ok []
selftest analyze_token_mismatch_caught: ok ['tokens differ UK-1 ntrex eng']
selftest RESULT: PASS (16/16 checks)
```
