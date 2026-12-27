# D-A16b, second base (Qwen3-1.7B): probe verdict

Data: `results/2026-12-22_req/core_da16b/` at 5ed9e875 (branch claude/2026-12-19-colab), A100, UK-0 probe only.
Code: `scripts/bits_da16.py` at 538fbe40.

The measured `train_meta.json` files record the Colab data dir; point `data_dir` at the local copy of
`core_da16b/` (it holds `dedup_log.json`) before running:

    python -B scripts/bits_da16.py probe-verdict \
      --base-dir $D/base --checkpoints 12.5M=$D/12.5M,25M=$D/25M,50M=$D/50M --out probe_verdict.json

where `$D` is `core_da16b/measure/probe`. The output is byte-identical to the committed `probe_verdict.json`.
Rule: did(50M) >= 0.10 -> main runs, else stop. Result: stop.
