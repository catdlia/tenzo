# D-A21 code and French windows (26.12)

- French windows in commit 395c2a39: `make_french_ids.py`; NTREX fra_Latn 32 windows (same rows/bounds as
  English, 9743 tokens, sha256 92d7d0a6...), WMT24++ en-fr_FR at revision fd7405c0 (32 windows, 10460
  tokens, sha256 9bd2e87b...); window hashes and source hash in `ids_meta.json`. Full qwen_nobos group for
  8 WMT languages + fra was added (new group; existing groups untouched).
- Tokenizer parity: `tokenizer_parity.json` verifies the three Qwen3 tokenizers (Base @49e3418f sha c038...
  and DE/FR @a53d601e/fe14e4e5 sha aeb133...) re-encode the committed qwen_nobos ids byte for byte on all
  18 files (9 NTREX + 9 WMT24++).
- `scripts/bits_da21.py`: measure (legacy32, cache u8..u64, qwen_nobos, default rows 3, optional split),
  memory-probe on the longest qwen_nobos WMT window, check-ids, verdict, selftest.
- Verdict gates first: exact three model dirs, regime legacy32, ids_group qwen_nobos, eager <1e-3, same
  hardware, 32 windows, KL monotone/finite, identical tokens n in every window/language across all three
  models, committed ids sha256, and the **cross NLL gate** on WMT24++:
  NLL(DE,deu) < NLL(FR,deu) and NLL(FR,fra) < NLL(DE,fra); ratios to base printed descriptively.
  No numbers are returned if a gate fails.
- Rule (PLAN §24/agy): not repeated first if hi(mean per_token) < 0.12; repeated if lo(deu per_token)>0 and
  lo(fra per_token)>0; otherwise undetermined. Beside: same_text, placebo max over unordered pairs of the
  six untaught non-English languages, against-base descriptive, no-anchor 0.5 log2 KL at u16.
- Label: `CoT-SFT, ~10B tokens`, separate from CPT pairs.

## Kaggle T4x2 launch (26.12)

- `notebooks/kaggle_da21.py` — той самий Kaggle-раннер, що `kaggle_da20.py`: чистий clone, checkout `CONFIG["commit"]`, `transformers==...`, завантаження закріплених ревізій через `huggingface_hub.snapshot_download` у `/tmp/model`, логи `da21_*.log`, `kernel_meta.json`.
- 4 job JSON у `notebooks/kaggle_jobs/`: `bits_da21_qwen38b.json` (`Qwen/Qwen3-8B-Base` @`49e3418f...`, `--run-name qwen3-8b`), `bits_da21_qwen38b_de.json` (`lightonai/Qwen3-8B-DE` @`fe14e4e5...`, `--run-name qwen3-8b-de`), `bits_da21_qwen38b_fr.json` (`lightonai/Qwen3-8B-FR` @`a53d601e...`, `--run-name qwen3-8b-fr`) — усі `measure ... --device cuda --split --rows 5` (legacy32 у коді); `bits_da21_probe_qwen38b.json` — `memory-probe --device cuda --split` на найдовшому грецькому вікні (`wmt24pp_qwen_nobos_ell_5`, 1614 токенів), спершу `--rows 2`, потім `--rows 5`.
- Якщо проба з `--rows 5` — OOM, у трьох `measure` job змінити `--rows 5` на `--rows 2` однаково для всіх трьох. `peak_target` у `bits_da21.py` уже `("wmt24pp", "ell", 5)` (фікс як 377d99fb). Логіку, правило й гейти не змінено.
- Тести: `bits_da21.py selftest` 11/11 PASS; `results/2026-12-25_ds/da21/test_kaggle_da21.py` 41/41 PASS (offline mock `snapshot_download` + subprocess, перевірка 4 job JSON, `--split`/`--rows 5`/`peak_target`).
