# D-A18 verdict (second base for the 9B pair)

Code `scripts/bits_da18_da19.py` at f1e8c442 (ds). Data `results/2026-12-22_req/core_da18/` on branch
`claude/2026-12-19-colab` at f00f0a09 (cloud, one A100-SXM4-40GB; the fields named `sibling_l4`
hold the numbers of this one card). No path or data changes.

```
git archive f1e8c442 | tar -x -C code
git archive origin/claude/2026-12-19-colab results/2026-12-22_req/core_da18 | tar -x -C data
D=data/results/2026-12-22_req/core_da18
python -B code/scripts/bits_da18_da19.py verdict \
  --dirs pretrained=$D/gemma-2-9b,instruct=$D/gemma-2-9b-it,mamaylm-9b=$D/mamaylm-9b,bggpt-9b=$D/bggpt-9b \
  --l40s-siblings results/2026-12-22_support/cache_siblings.json --out verdict.json
```
Opened once, 26.12.
