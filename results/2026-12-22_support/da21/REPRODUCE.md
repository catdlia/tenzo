# D-A21 verdict (Qwen3-8B: DE vs FR, CoT-SFT siblings)

Code `scripts/bits_da21.py` at 3d31936a (ds; selftest 11/11). Data on branch `agent2/2026-12-24-agy` at f3c836d6:
`results/2026-12-24_agy/da21/{qwen3-8b,qwen3-8b-de,qwen3-8b-fr}/` (Kaggle T4x2, `--split --rows 5`, legacy32).

```
git archive 3d31936a | tar -x -C code
git archive f3c836d6 results/2026-12-24_agy/da21 | tar -x -C data
D=data/results/2026-12-24_agy/da21
cd code/scripts
python -B bits_da21.py verdict --dirs qwen3-8b=$D/qwen3-8b,qwen3-8b-de=$D/qwen3-8b-de,qwen3-8b-fr=$D/qwen3-8b-fr --out verdict.json
```
Opened once, 27.12.
