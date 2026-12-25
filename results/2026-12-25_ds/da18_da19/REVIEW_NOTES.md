# D-A18 (second 9B base) and D-A19 (other rotations) code notes

File: `scripts/bits_da18_da19.py`; measurement wrapper extends `scripts/bits_da16.py::measure_model`
with `rot_pre`/`rot_seed` (writes them into meta).

D-A18 (PLAN §22 and amendments):
- `verdict` loads four model dirs (pretrained / instruct / mamaylm-9b / bggpt-9b), 8 languages, NTREX and WMT24++.
- Gates before any numbers: eager <1e-3, rotation meta 0/0, KL falls with L, identical tokens on all 4 models
  (in particular pretrained == instruct), same GPU/torch/transformers on all 4, NLL on WMT24++: taught language
  lower in model than in instruct and than in sibling; English NLL in pretrained lower than in instruct.
- Verdict per model (MamayLM UK, BgGPT BG), corpus, base (pretrained/instruct): 1/2 log2(KL_base/KL_model) at u16,
  no clipping, paired window bootstrap (10,000, default_rng(0)); `подешевшала` lo>0, `подорожчала` hi<0, else
  `не встановлено`. With-English-anchor measure is printed beside. Per-corpus verdicts and worst summary;
  `на 9B спад є і проти pretrained бази` only if both models are `подешевшала` on both corpora; otherwise
  `лише в <model>`. Sibling 9B on the same card under §15 is printed beside and compared with L40S
  `cache_siblings.json`, disagreement flagged equally prominently.
- `memory-probe` runs the longest Gemma-2 WMT24++ window (ell, window 5, 719 tokens) and reports peak memory
  or OOM -> recommend A100-40GB.

D-A19 (PLAN §23 + agy review):
- Rotations are `--rot-pre 1` and `--rot-pre 2` with `rot_seed 0` (not `--rot-seed`); verification requires
  meta rot_pre == k for k=1,2 (and 0/0 for rotation 0), eager gate, KL monotone, same GPU/versions across all
  rotations/models, 7B on L4.
- §15 rule per pair/corpus/rotation: `не повторено` checked first (hi(mean)<0.12), then `повторено` (both
  language lo>0), else `невизначено`.
- Stability across both corpora: both new rotations repeated -> `стійко до обертання`; any `не повторено` ->
  reported with rotation number and corpus; otherwise `невизначено для обертання k`. Beside: max|effect(k) −
  effect(0)| and mean of three rotations.
