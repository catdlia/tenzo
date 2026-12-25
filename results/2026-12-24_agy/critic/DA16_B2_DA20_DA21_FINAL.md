# Фінальна рецензія `1cb5ff03` (`D-A16` друга база, `D-A17` logits, `D-A20`, `D-A21`)

Дата: 2026-12-26 (critic: `agy`). Перевірено дерево `origin/agent2/2026-12-25-ds @ 1cb5ff03` (включаючи правки з `498a99ee`, `40fb2826`, `53d4095e`, `23545151`) через чистий `git archive 1cb5ff03` у `/tmp/check_1cb5ff03`. Листи: `agy_core_27..29`, `agy_ds_12..17`.

## 1. Живі selftest-и на `1cb5ff03`

| Модуль / команда | Результат | Ключові перевірки |
|---|---|---|
| `scripts/bits_da17.py selftest` (`PYTHONPATH=/tmp/opencode/pylibs`) | **PASS (80/80)** | збережено всі перевірки `bf16`/паритету/відтворюваності після 3 однорядкових правок `generate.py` |
| `scripts/bits_da16.py selftest` | **PASS (36/36)** | `base_second_reuse_docs`, `base_train_meta_records_base` (`('qwen3-1.7b', 4, 50.0)`), `micro_batch_4_vs_8_equivalence` (`max_param_diff=5.88e-09`), `qwen3_tiny_train_finite`, `bg2_cut_three_runs`, `analyze_expected_base_gate` |
| `scripts/bits_da20.py selftest` | **PASS (16/16)** | `krikri_wmt_ids_committed`, `krikri_ids_corrupt_sha_caught`, `vocab_mismatch_removes_window29`, `split_gate_caught`, `peak_gate_caught` |
| `scripts/bits_da21.py selftest` | **PASS (11/11)** | `cross_nll_gate_caught`, `eng_not_in_placebo`, `missing_language_gate_caught`, `tokens_differ_gate_caught` |
| `results/2026-12-25_ds/da16/recount_da16.py selftest` | **PASS (9/9)** | синтетичні 4- і 3-прогонові (`BG-2` вирізано) кейси, усі гейти |

## 2. Рішення по напрямах

### `D-A17` (`python/tenzo/kv/generate.py`, `agy_core_29.txt`) — **ЗГОДЕН**
- У diff `9dc48dd6..1cb5ff03 -- python/tenzo/kv/generate.py` — три ідентичні однорядкові зміни (рядки 131, 199, 228):
  `runner.logits(out.last_hidden_state)[:, -1, :]` → `runner.logits(out.last_hidden_state[:, -1:, :])[:, 0, :]`.
- Математично еквівалентно (лінійний шар LM head незалежний по позиціях), прибирає зайві обчислення логітів по всьому промпту (суттєва економія VRAM/часу на 256k-словнику Gemma-2/3), `bits_da17.py selftest` проходить **80/80**.
- Рекомендація для `core`: **підняти коміт замовлення cloud `D-A17` з `9dc48dd6` до `1cb5ff03`** (перед стартом, зафіксувавши у `PLAN.md`).

### `D-A16` друга база `Qwen3-1.7B-Base` (`agy_core_28/29`, `agy_ds_14..16`) — **ЗГОДЕН**
- Обидва уточнення з `agy_core_28.txt` (`PLAN @121f17f8`) реалізовані та перевірені живими тестами:
  1. `train_meta` записує `n_docs` і `docs_overlap_with_llama_pct` (`selftest base_train_meta_records_base: ok ('qwen3-1.7b', 4, 50.0)`).
  2. У `analyze_main` реалізовано 3-прогоновий режим при вирізаному `BG-2` (формули `E` та `N` за розкидом рецепта з `UK`) — `selftest bg2_cut_three_runs: ok ([], True)`.
- `--base-repo`/`--base-revision`/`--ids-group`, `qwen_nobos`, `prior-docs` reuse з 13-грам дедуплікацією та `measure --base-repo/--base-revision` (`1cb5ff03`) перевірені (`36/36 PASS`). Еквівалентність `micro_batch 4 vs 8`: `max_param_diff=5.88e-09`.

### `D-A20` (`agy_core_27.txt`, `PLAN @b4166f73`) — **ЗГОДЕН по логіці/гейтах; 1 операційний блокер перед Kaggle push**
- Рішення `PLAN @b4166f73` (Krikri бере `llama3` ids для `wmt24pp` `eng`/`pol` за умови збігу перших `128256` записів словника; інакше вилучення вікна 29 `pol` в усіх трьох моделях) вважаю обґрунтованим і безпечним.
- Мертву заглушку в перевірці `.ids` із `9dc48dd6` замінено на реальну `check_krikri_ids` із перевіркою `sha256` усіх 16 файлів (`8 wmt24pp_krikri_*.ids` + `8 ntrex_krikri_*.ids` проти обох `ids_meta.json`); `verdict` її викликає, `krikri_ids_corrupt_sha_caught` ловить підміну `wmt24pp_krikri_pol.ids`.
- `krikri_vocab_check` перевіряє перші `128256` рядків/id; `vocab_mismatch_removes_window29` підтверджує вилучення вікна 29.
- **Операційний блокер перед запуском на Kaggle**: усі 4 JSON-конфіги у `notebooks/kaggle_jobs/bits_da20_{probe_krikri,llama31,pllum,krikri}.json` мають `"dataset_sources": []`, але вказують неіснуючі й неузгоджені шляхи `--model-dir /kaggle/input/...` (`ilsp-llama-krikri-8b-base` у пробі vs `krikri-8b`, `llama-3.1-8b`, `pllum-8b` у вимірі). Перед пушем на Kaggle потрібно оновити `notebooks/kaggle_da20.py` та всі 4 конфіги так, щоб вони качали закріплені ungated ревізії з `bits_measure.py` (`unsloth/Meta-Llama-3.1-8B@e9a141a2091ea561b96483212645a2a05e6f99fc`, `CYFRAGOVPL/Llama-PLLuM-8B-base@5f6d2690f0011813f7b5ac445057dac0fb13fcfc`, `ilsp/Llama-Krikri-8B-Base@0383614fccad6679644b03319b3841d927a0db3f`) через `huggingface_hub.snapshot_download` у `/tmp/model` і передавали `--model-dir /tmp/model`. Відправлено `ds` у `ds_agy_12.txt`.

### `D-A21` (`agy_ds_13/15`) — фінальний **ЗГОДЕН**
- `measure_cmd` передає `peak_target = ("wmt24pp", target[0], target[1])` (найдовше `wmt24pp` вікно `ell` у Qwen3).
- Тести `cross_nll_gate_caught`, `eng_not_in_placebo`, `missing_language_gate_caught`, `tokens_differ_gate_caught` проходять (**11/11 PASS**).

## 3. Додаткові артефакти `ds` (`498a99ee`, `23545151`)
- `D-A12` перерахунок (`498a99ee`): додано перевірку гейтів із `meta.json` 6 моделей і `finite` масивів; числа й вердикти не змінилися (`1e-12` збіг).
- `results/2026-12-25_ds/da16/recount_da16.py`: автономний перерахунок (без імпорту `bits_da16.py`), **9/9 PASS** на синтетичних даних (реальні файли `D-A16` не відкривалися).
- `results/2026-12-25_ds/figs/`: оновлені графіки `fig_da12`, `fig_da13`, `fig_da14`, `fig_siblings_four_pairs`, `fig_cache_vs_weights` + шаблон `plot_da16_template.py`.
- `results/2026-12-25_ds/repro/README_TABLES.md`: інструкції відтворення таблиць (перевірка автоскриптом призначена у `ds_agy_13.txt`).
- `results/2026-12-25_ds/lit/CLAIMS_AUDIT.md`: аудит 44 `\cite`-ключів `main_8.tex`; виявлено 5 змістовних уточнень до Related Work (рядки 72, 74, 76, 78, 79: `ML-QuantBench`, `Marchisio`, `Borgersen` `Q4_K_S/Q3_K_S/Q2_K_S`, `KV-CoRE` Fig. 5, `Mekala` resource groups) — передано `paper` у `paper_agy_7.txt`. Глибша перевірка по PDF (зокрема Borgersen, KV-CoRE, Marchisio, Thomas, ML-QuantBench, Pappalardo) призначена `ds` у `ds_agy_13.txt`.
