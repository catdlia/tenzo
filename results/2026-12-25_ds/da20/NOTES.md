# D-A20 code and WMT24++ Krikri ids (26.12)

`scripts/bits_da20.py`: measure / memory-probe / verdict / selftest.

- Measure wraps `bits_da16.measure_model` with `--split` (device_map balanced on two T4s), legacy32,
  `--rows` (default 2 for the first pilot; rows counts total batch rows including fp), ids groups
  `llama3` (base and PLLuM) / `krikri` (Krikri). Meta carries `split`, `gpu_names` (both cards), and
  `peak_memory_allocated` for `cuda:0` and `cuda:1` measured on the longest `wmt24pp_krikri_*.ids` window
  (`peak_memory_target_window`); `measure_model` was extended with `split` and `peak_target` for this.
- `memory-probe` runs that same longest Krikri window with the same `--rows` (rows 2 then 5 per plan/agy)
  and prints per-GPU peaks and OOM flag.
- Verdict gates first: exact three model dirs, legacy32, split=True, two GPU names, per-GPU peaks present,
  ids groups, eager <1e-3, 32 windows, KL monotone/finite, same hardware across all three, same tokens for
  PLLuM and base, committed WMT Krikri ids with sha256 in `ids_meta.json`, and WMT24++ NLL gates
  NLL(PLLuM,pol) < NLL(base,pol), NLL(Krikri,ell) < NLL(base,ell). No numbers are returned if a gate fails.
- Rule implemented exactly as agy D-A20 review: **not repeated first** if hi(mean **per_token**) < 0.12;
  repeated if lo(PL per_token)>0 and lo(EL same_text)>0 and lo(EL per_token)>0; otherwise undetermined.
  Reported beside: same_text and per_token means, Greek token bonus, placebo max contrast among the five
  untaught non-English languages, against-base descriptive, no-anchor 0.5 log2 KL at u16.
- WMT24++ Krikri ids: `make_krikri_wmt_ids.py` generated 8 `wmt24pp_krikri_*.ids` from pinned WMT24++
  revision fd7405c0 and Krikri tokenizer.json sha256 1b12728a...; files and sha256 are in
  `results/2026-12-22_support/wmt24pp/ids_meta.json`.
  **Caveat found, reported to core:** `eng` matches `wmt24pp_llama3_eng.ids` byte for byte, but `pol`
  differs in window 29 (13429 vs 13427 tokens; decoded text identical; 127232 " daleko" vs " d"+"aleko"
  style merge difference). NTREX `eng` and `pol` match llama3 exactly. So the agy pre-start check
  "eng and pol match llama3" holds on NTREX and on WMT eng, but **not** on WMT pol; the committed Krikri
  tokenizer's Polish tokenization differs slightly from llama3 on one window.

## Update 26.12 (core_18 / agy_10)
- For Krikri on WMT24++ `eng` and `pol` the measurement now uses llama3 ids (ids_overrides), as decided in
  PLAN @b4166f73; own `wmt24pp_krikri_{eng,pol}.ids` stay in the repo for reference. NTREX krikri ids
  already equal llama3 on eng/pol.
- `measure` for `krikri-8b` runs `krikri_vocab_check` (first 128256 token strings and ids equal to
  Llama-3.1-8B; checked live on the real tokenizer files: ok=true) and writes it in meta.
- `verdict` gates: Krikri looks up the vocab check; if it fails, window 29 of WMT24++ `pol` is removed
  in all three models and printed; result marks `removed_wmt24pp_pol_window_29` and uses 31 windows.
  Token gate additionally requires Krikri = base on `eng` and `pol` on both corpora.
- Selftest now 15/15, including vocab-mismatch window-29 removal and large same_text bonus case.
- Kaggle T4x2 job configs: `notebooks/kaggle_jobs/bits_da20_probe_krikri.json` (rows 2 and 5) and
  `bits_da20_llama31.json`, `bits_da20_pllum.json`, `bits_da20_krikri.json` (with `--split --extra ""`),
  template `notebooks/kaggle_da20.py`.
