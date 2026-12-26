# D-A16 verdict, first base (Llama-3.2-1B)

Code: `scripts/bits_da16.py` at f1e8c442 (ds). Data: `results/2026-12-22_req/core_da16/` on branch
`claude/2026-12-19-colab` at 4c92d71e (cloud, one A100-SXM4-40GB).

One path change, no change to code or numbers: each `train_meta.json` records `data_dir` as the Colab
path. The dedup gate reads `<data_dir>/dedup_log.json`, so in a scratch copy of `measure/main/` the field
`data_dir` was set to the local `core_da16/` folder, which holds the same `dedup_log.json`
(sha256 c3d1bb909f76f9e2262704752c97f0a12385229551b367e58b5dce1032a16675, `final_overlap_zero: true`).

```
git archive f1e8c442 | tar -x -C code
git archive 4c92d71e results/2026-12-22_req/core_da16 | tar -x -C data
R=data/results/2026-12-22_req/core_da16; cp -r $R/measure/main main_local
# set "data_dir" to $R in every main_local/*/train_meta.json
D=main_local
python -B code/scripts/bits_da16.py verdict --base-dir $D/base \
  --runs UK-1=$D/UK-1,UK-2=$D/UK-2,BG-1=$D/BG-1,BG-2=$D/BG-2 \
  --weights-base $D/base_wq \
  --weights-runs UK-1=$D/UK-1_wq,UK-2=$D/UK-2_wq,BG-1=$D/BG-1_wq,BG-2=$D/BG-2_wq \
  --probe-train-meta $R/train/UK-0/train_meta.json --out verdict.json
```
Opened once, 26.12.
