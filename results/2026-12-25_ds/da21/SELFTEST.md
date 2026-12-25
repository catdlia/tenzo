# Selftest (da21)

Command: `python3 scripts/bits_da21.py selftest`

Output (exit code 0):
```
Running as unit: run-p887187-i890232.scope; invocation ID: a0e2bd8f58f14692a41feaec2f18a248
selftest rule_not_repeated_first: ok 
selftest rule_repeated: ok 
selftest rule_undetermined: ok 
selftest ids_gate: ok []
selftest tokenizer_ids_same_all_18: ok 
selftest synthetic_gates_pass: ok []
selftest synthetic_repeated: ok повторено
selftest tokens_differ_gate_caught: ok ['tokens differ qwen3-8b-fr vs base ntrex pol']
selftest cross_nll_gate_caught: ok ['cross NLL gate: NLL(DE,deu) not lower than NLL(FR,deu)']
selftest eng_not_in_placebo: ok 
selftest missing_language_gate_caught: ok ['missing qwen3-8b-de ntrex ell']
selftest RESULT: PASS (11/11 checks)
```
