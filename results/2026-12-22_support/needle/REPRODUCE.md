# Needle (long, part 2, L3 and L4), three models

Code: `scripts/long_needle_analyze.py`, `scripts/long_needle_check.py` at 56285dfa
(branch `claude/2026-12-22-long`); rules in `results/2026-12-22_long/PLAN.md` (L3, L4, L-A6,
amendment of 24.12 07:20). Llama-3.1-8B and Qwen2.5-7B: L4 runs already in that branch
(`data/needle_qwen2.5-7b/`, raw outside git). Gemma-3-4B: Kaggle 2x T4, kernel
`tenzo-long-needle-gemma`, commit 56285dfa, two language lanes; outputs in
`data/needle_gemma-3-4b/lane{0,1}/` (raw prompt texts not committed, only their sha256; they match
`needle_gemma-3-4b_l4prep.sha256`).

```
N=<L4 needle raw>; K=<Kaggle output>
D="$N/llama-3.1-8b.main.8192 $N/qwen2.5-7b.main.8192 $K/lane0/gemma-3-4b.main.8192 $K/lane1/gemma-3-4b.main.8192"
python -B scripts/long_needle_analyze.py $D --mk-only gemma-3-4b --out needle.json
python -B scripts/long_needle_check.py --dirs $D --cond q4_0 --mk-only gemma-3-4b --tok \
  llama-3.1-8b=<Meta-Llama-3.1-8B tokenizer.json> qwen2.5-7b=<Qwen2.5-7B tokenizer.json> \
  gemma-3-4b=<gemma-3-4b-pt tokenizer.json>
python -B scripts/long_needle_analyze.py $N/llama-3.1-8b.main.8192 $K/lane0/gemma-3-4b.main.8192 \
  $K/lane1/gemma-3-4b.main.8192 --mk-only gemma-3-4b --out needle_nofloor.json   # description, not a verdict
```
Gemma-3-4B is MK only (MV < 20 % at selection). Gemma ran on T4, the other two on L4; each
comparison f16 vs q4_0 is within one model on one card. Opened once, 26.12.
