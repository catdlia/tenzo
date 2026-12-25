# D-A20 Kaggle T4x2 configuration (all three models in one session, legacy32, --split)

Exact same configuration for all three models: `--device cuda --split --rows R --eager-windows 2`
with default schemes `u8,u11,u16,u23,u32,u64` (no `extra`/`noq`/`q4_0`); one session, both T4 cards,
same torch/transformers. Model dirs are local (downloaded outside git).

1. Memory probe on the longest `wmt24pp_krikri_*.ids` window (`wmt24pp_krikri_ell_*`), both GPUs:
   ```
   python3 scripts/bits_da20.py memory-probe --model-dir DIR_KRIKRI --run-name krikri-8b --split --rows 2
   python3 scripts/bits_da20.py memory-probe --model-dir DIR_KRIKRI --run-name krikri-8b --split --rows 5
   ```
   Take `--rows 5` for all three models iff the `--rows 5` probe passes on both cards; otherwise use
   `--rows 2` for all three. Record `gpu_names` and `peak_memory_allocated` for `cuda:0` and `cuda:1`.

2. Measure all three models with the chosen R (same R for all):
   ```
   python3 scripts/bits_da20.py measure --model-dir DIR_BASE --run-name llama-3.1-8b --out OUT/base --split --rows R
   python3 scripts/bits_da20.py measure --model-dir DIR_PLLUM --run-name pllum-8b --out OUT/pllum --split --rows R
   python3 scripts/bits_da20.py measure --model-dir DIR_KRIKRI --run-name krikri-8b --out OUT/krikri --split --rows R
   ```

3. Verdict (gate-first; no numbers if any gate fails):
   ```
   python3 scripts/bits_da20.py verdict --dirs llama-3.1-8b=OUT/base,pllum-8b=OUT/pllum,krikri-8b=OUT/krikri --out OUT/verdict.json
   ```
Meta of each model carries `split=true`, both `gpu_names`, per-GPU `peak_memory_allocated` measured on
`peak_memory_target_window` (longest Krikri WMT window), `rows_per_batch=R`, `regime=legacy32`.
