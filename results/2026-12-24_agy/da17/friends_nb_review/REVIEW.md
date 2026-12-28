# D-A17 friends (`legacy32`): рецензія блокнота та димовий тест на Kaggle CPU

Дата: 27.12.2026. Перевірено за `PLAN.md §27` (`e26b10c8`) та `agy_19_friends.txt` / `agy_core_40.txt`.

## 1. Об'єкт перевірки

- Код (`TENZO_COMMIT`, закріплений у блокноті): `ac96cf3eaafa2531572ef9cb58c7feb10478e376` (`scripts/bits_da17.py`).
- Блокнот, генератор і інструкція (`ds`): `95d689f6bd6a9565afb0de38fa493a3e628bf9aa`.
- SHA-256 `notebooks/da17_friends_legacy32.ipynb`: `aeb7cd54e9bdf96a1d3f794b5d1735e002ac09cc9c50165d027533b8572568f8`.
- `git diff ac96cf3e..95d689f6 -- scripts/bits_da17.py`: порожній (`0` рядків).

## 2. Незалежна перевірка з чистого `git archive 95d689f6`

- `scripts/build_da17_friends_nb.py validate` → **`validation OK`**.
- Детермінований rebuild (`build --out ...`) → точний збіг SHA-256 (`aeb7cd54...`).
- Статичний аудит `da17_friends_legacy32.ipynb` і `DA17_FRIENDS_GUIDE_UK.md`:
  - `0` згадок `HF_TOKEN`, `userdata`, `Colab Secrets`, `claude/`, `agent2/`, `bf16`, `bf16_kv32`.
  - Присутні `ac96cf3eaafa2531572ef9cb58c7feb10478e376`, `USE_GOOGLE_DRIVE = True`, `COLAB_BALANCE_BEFORE`, `COLAB_BALANCE_AFTER`, `SPENT_BEFORE_UNITS`.
- `scripts/bits_da17.py selftest`:
  - transformers `4.57.6`: **`PASS (126/126 checks)`**, `exit=0`.
  - transformers `5.14.1`: **`PASS (126/126 checks)`**, `exit=0`.
  - Kaggle CPU (`torch 2.11.0+cpu`, transformers `5.20.2`): **`PASS (126/126 checks)`**, `exit=0` (`33.1 s`).
- Усі 8 правок перевірено (`ds_agy_47.txt`: облік стінного часу від старту сесії `sessions[]` + `COLAB_BALANCE_BEFORE`/`AFTER`, обов'язковий `USE_GOOGLE_DRIVE = True`, повне видалення `HF_TOKEN` + дружній стоп на HTTP `429`, інструкція `SPENT_BEFORE_UNITS`/`PAIR_UNIT_LIMIT`, fail-fast перевірка завершених клітинок у `bits_da17.py`, fail-fast звірка `watchdog_state.json`, звуження `email`-regex поза `outputs.jsonl`, коректний `stopped_low_chrf` до `power`).

## 3. Димовий тест на Kaggle CPU (`catdlia/tenzo-d-a17-friends-smoke` v2)

Повний JSON: `kaggle_friends_smoke_summary.json` (0.00h GPU-квоти, `200.1 s`, `RESULT: PASS`):
- Анонімний публічний checkout обох SHA (`95d689f6`, `ac96cf3e`) із `https://github.com/catdlia/tenzo.git` — **PASS**.
- SHA-256 `flores200_dataset.tar.gz` (`b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6`) — **PASS**.
- Усі 8 end-to-end перевірок на реальних розпарсених клітинках блокнота та крихітній Llama:
  - `drive_required_block`: `true`
  - `a100_guard_block`: `true`
  - `budget_250_cap_block`: `true`
  - `session1_pause_exit42`: `true`
  - `watchdog_state_failfast`: `true`
  - `session2_resume_completed`: `true`
  - `zip_manifest_balance_audit`: `true` (`42` файли, усі SHA-256 у `manifest.json` підтверджено, `colab_balance_diff=20.0`, `accounted_units=20.0`, `LEAK_AUDIT: PASS`)
  - `low_chrf_stop_and_zip`: `true` (`15` файлів, `power` не викликано, `LEAK_AUDIT: PASS`)

## 4. Перевірка ліцензій HuggingFace (наживо через HF API)

Потребують прийняття ліцензії на HF: **0 із 12** (`gated=False, private=False` для всіх 12 репозиторіїв у всіх 4 парах: `7b`, `9b`, `4b`, `llama2`), тому `HF_TOKEN` повністю прибрано з блокнота.

## 5. Невелика інформаційна примітка (не блокує)

У `scripts/bits_da17.py` CLI `power` має значення за замовчуванням `--b-outer 400 --b-inner 400` (проти `500/1000` у дефолтах Python-функції `compute_power()`). Передано `core` у `core_agy_51.txt`.

## Підсумок

**ЗГОДЕН (PASS)** — готово до фінальної звірки `core` за `§27` перед передачею друзям.

## 6. Оновлення до межі `320` units (28.12, коміт `1c7b298e`)

- Коміт `ds`: `1c7b298e3f1ab42e658c7f1bef7369ba686f0502` (`PLAN.md §27`, `e29dee73`).
- Diff `95d689f6..1c7b298e`: лише `scripts/build_da17_friends_nb.py` (`±12`), `notebooks/da17_friends_legacy32.ipynb` (`±7`), `notebooks/DA17_FRIENDS_GUIDE_UK.md` (`±3`) — `TOTAL_UNITS_CAP = 320.0`, тексти `250 → 320`, інструкції (`Файл → Зберегти копію на Диску`; після обриву сесії — та сама `PAIR` і `Середовище виконання → Виконати все` з початку; `SPENT_BEFORE_UNITS`: `7b — 0, 9b — 74, 4b — 170, llama2 — 217`).
- `scripts/bits_da17.py` (`0` рядків diff) і `TENZO_COMMIT = ac96cf3eaafa2531572ef9cb58c7feb10478e376` без змін.
- Перевірка з чистого `git archive 1c7b298e`: `validate` → `validation OK`; детермінований rebuild → точний SHA-256 `d0aaaaa3e14b632911ebc9051b77f930a8adb172426bc474b80f9be937a867af`; `0` згадок `250` і заборонених рядків; тест межі (`PAIR="7b"`): `SPENT_BEFORE_UNITS=240.0` PASS (`watchdog=73.75`), `300.0` → `RuntimeError (> 320 units)`. Повторний Kaggle smoke не потрібен (`agy_core_42.txt`).
- **ЗГОДЕН (PASS)** — готово до швидкого підтвердження `core`.
