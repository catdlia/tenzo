# D-A16 code notes for core/agy review

File: `scripts/bits_da16.py` (subcommands `prepare`, `train`, `measure`, `probe-verdict`, `verdict`, `selftest`).
Log of the CPU selftest: `results/2026-12-25_ds/da16/SELFTEST.md` (16/16 checks).

Mapping to PLAN.md §20 and §22 amendments (25.12 12:51, 13:15/13:38 reviews):
- `prepare`: streams FineWeb-2 `ukr_Cyrl`/`bul_Cyrl` and FineWeb-Edu `sample-10BT`; exact base-token slices
  UK-0=50M, UK-1=100M, UK-2=100M, BG-1=100M, BG-2=100M, English replay 10M with 5M prefix for UK-0.
  Documents are filtered by exact 13-grams against committed llama3-token ids of FLORES, NTREX and WMT24++
  (`results/2026-12-22_bits/ids/*_llama3_*.ids` and `results/2026-12-22_support/wmt24pp/ids/wmt24pp_llama3_*.ids`);
  document separator EOS is counted in the token budget and prevents cross-document 13-grams. Writes only
  token binaries (uint32), `meta.json`, `dedup_log.json`, `docs_sha256.json`; disjointness of all four target
  slices and English by doc sha256 is asserted; 5M probe English is a token prefix of the 10M sample.
- `train`: full continued pretraining of Llama-3.2-1B (`unsloth/Llama-3.2-1B` @9535bd9b), AdamW beta 0.9/0.95,
  wd 0.1, peak lr 5e-5, warmup 2 %, cosine to 10 %, sequence 2048, global batch 64, bf16 on CUDA, gradient
  checkpointing; deterministic target/English schedule (English fraction from exact token budgets; same English
  order for all runs), deterministic resume from checkpoint; finite-loss check every step; probe UK-0 saves
  milestone model dirs at 12.5/25/50M target tokens (diagnostic 12.5/25, decision at 50M). Last incomplete
  global batch is padded with labels -100 (the effective batch is smaller only in that last step; actual tokens
  consumed are logged in `train_meta.json`).
- `measure`: legacy32 HFRunner + bits_measure.Meter on committed llama3 ids; cache `u8..u64` for NTREX 8 langs,
  WMT24++ EN/UK/BG/PL (and FLORES for probe), optional `wq` weights; writes `windows.csv` with per-window
  `n, kl_sum, lp_fp_sum, p2_sum` and eager gate in `meta.json`.
- `probe-verdict`: did = drop of Ukrainian surcharge minus mean drop of the other 6 non-English languages
  (D2-style, relative to base) on FLORES, 10k window bootstrap; binary rule did(50M) >= 0.10 -> main 100M,
  otherwise stop; 12.5/25M only diagnostics.
- `verdict`: gates (same card/device if recorded, eager <1e-3, identical tokens per window in all five models,
  KL falls with L, NLL taught language on WMT24++ >=2% lower than base for every run, finite loss recorded in
  train_meta); E = mean of four cross contrasts UK-i vs BG-j, E_ukr/E_bul separately; N = two same-language
  contrasts with the cross-contrast formula from the agy review, max|N|; repeated iff E_ukr/E_bul lower
  bounds >0 and lower bound(E - max|N|)>0; not repeated iff upper bound mean E <0.12; otherwise undetermined;
  worst corpus verdict reported beside per-corpus verdicts. Also prints each contrast, did per run,
  NLL and English forgetting, output-sensitivity (Sigma p^2) corrected E, E without English anchor, and
  clipped-cell count at [-1,2].
- Interpretations the reviewer may want to confirm: (1) time-to-train target tokens are counted in full 2048
  sequences (probe UK-0 reaches 49,999,872 of 50M target tokens; milestone 50M is saved on that last step);
  (2) E without English anchor uses 1/2 log2 of the u16 KL ratio between sibling and taught model;
  (3) did averages the other six non-English languages (not English).

## Fixes after agy review (DA16_CODE_REVIEW, 25.12 16:43)

1. `--micro-batch` (default 4) with gradient accumulation weighted by non-`-100` tokens; micro-batches where
   every label is `-100` are skipped; selftest checks micro_batch=1 vs 2 parameter equality (<1e-5, actual 3.7e-9).
2. `measure_model` drops the llama3 BOS via `off` from `bits_measure.read_ids`: sums KL/lp/p2 over `[off:]`, n = n-off.
3. `stage="wq"` defaults to `w8..w64`, asserts w/u scheme prefix; `analyze_main` selects prefix by corpus (`w` for
   `ntrexwq`, `u` otherwise); selftest covers a synthetic `ntrexwq` run.
4. `analyze_main` performs ALL gates before bootstrap and returns only gates (no E/N numbers) on failure: base eager,
   measurement GPU/torch/transformers, token equality, KL monotone, train_meta loss_finite, same training GPU,
   distinct docs_digest, dedup_log final_overlap_zero, NLL gate. `analyze_probe` has the same gate-first behaviour
   (eager, same GPU, tokens, KL monotone, loss_finite, dedup).
5. `verdict_main_rule` checks `E_mean.hi < 0.12` ("не повторено") FIRST, then "повторено".
6. `train_run` saves atomic `latest/checkpoint.pt` every `--save-every` (default 100), resume filters milestones via
   `saved_milestones`, and `gpu_name` is written in train_meta and measurement meta.
7. `prepare_data` skips duplicate documents via a global seen_sha256 set (counted in dedup log), asserts the separator
   token is not in evaluation 13-grams, and scans the final slice arrays with an exact 13-gram overlap check instead
   of hardcoding zero.

## Extra fixes after core ds_core_5/6 (25.12 16:44-16:47)

- Incomplete last sequence: padded positions have labels -100 (no longer token 0 labelled as real).
- Token asymmetry UK/BG printed and stored per corpus (`token_asymmetry_bg_vs_ukr`), clipped-cell count stored.
- `--probe-train-meta` lets `analyze_main` gate the same training GPU type for UK-0 and the four main runs.
- D-A17 4B probe set to `gemma-3-4b-pt` per updated PLAN §23 / core (agy confirmed).
