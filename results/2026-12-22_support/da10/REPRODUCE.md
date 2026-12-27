# D-A10 verdict (real llama.cpp KV cache q4_0, with and without rotation, vs the cache simulator)

Plan `results/2026-12-24_agy/PLAN_DA10.md` (branch `agent2/2026-12-24-agy`). Analyzer `scripts/bits_da10.py` and
`scripts/da10_kv_kl.py` at 73f51d2e (agy; gate fix a07bcc65, reviewed by ds). Measurements: Kaggle T4, llama.cpp
7b923e6, f16 weights, flash attention, cuBLAS f32; per-model commits 3f98f381 + a07bcc65 (tinyllama v2 a07bcc65,
salamandra and gemma-2 5c3b23b6, granite and falcon3 0d06176f, phi-4-mini 73f51d2e; code identical across them).
The raw per-window sums are in `kv/<model>.cuda/` (log.txt left out).

The analyzer reads the simulator cache, GGUF (D-A7) and iso controls of this branch, so it runs on this branch
with the two D-A10 scripts taken from 73f51d2e (the other imported modules are identical or only extended here):
```
git archive <this commit> | tar -x -C code
git show 73f51d2e:scripts/bits_da10.py > code/scripts/bits_da10.py
git show 73f51d2e:scripts/da10_kv_kl.py > code/scripts/da10_kv_kl.py
cd code/scripts
python -B bits_da10.py selftest
python -B bits_da10.py ../results/2026-12-22_support/da10/kv cuda   # writes results/2026-12-24_agy/da10.{json,csv}
```
Opened once, 27.12.
