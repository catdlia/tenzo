# D-A16 independent recount selftest (synthetic only)

Command: `python3 results/2026-12-25_ds/da16/recount_da16.py selftest`

Output (exit code 0):
```
Running as unit: run-p887207-i897451.scope; invocation ID: 70b1f5d37b914bb69bca7a5dc0dcd62d
selftest synthetic_four_runs_pass: ok []
selftest synthetic_three_runs_bg2_cut: ok []
selftest eager_gate_caught: ok 
selftest token_gate_caught: ok 
selftest kl_monotone_gate_caught: ok 
selftest nll_gate_caught: ok 
selftest gpu_gate_caught: ok 
selftest dedup_gate_caught: ok 
selftest loss_finite_gate_caught: ok 
selftest RESULT: PASS (9/9 checks)
```
