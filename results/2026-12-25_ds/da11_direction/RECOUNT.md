# Незалежний перерахунок D-A11 (напрямок перекладу)

Джерело: `origin/claude/2026-12-22-bits`, коміт `49e992850e7930cb4198d1998ed9634a4cc83ada` (дані `results/2026-12-22_support/wmtrev/data/<model>.{legacy32,fp32}/*.csv` та `results/2026-12-22_support/data/<model>.{legacy32,fp32}/windows.csv`, NTREX, variant a).
Скрипт: `recount_da11.py` (читає лише `git show`, **не імпортує** `scripts/bits_support.py`, `scripts/bits_analyze.py` або інші модулі оригіналу; власні реалізації `b_at`, `delta`, bootstrap, `ci`).
Запуск: `systemd-run --user --scope -q -p MemoryMax=4G python3 results/2026-12-25_ds/da11_direction/recount_da11.py` → `recount_da11.json`.

## Що зроблено

- Шість моделей: `tinyllama-1.1b` (fp32), `salamandra-2b`, `gemma-2-2b-it`, `granite-3.3-2b`, `falcon3-3b`, `phi-4-mini` (legacy32).
- Корпуси: `revces` (ces), `revdeu` (deu), `revtur` (tur), `fwd18` (ces/deu/tur), `revpol` (pol), `revukr` (ukr); для NTREX — `windows.csv` корпусу `ntrex`, variant `a`.
- Гейт для кожного CSV: сумарна KL за 32 вікнами спадає з рівнем `u8,u11,u16,u23,u32,u64` (усі перевірки пройдено).
- Дві міри: `same_text` (ваги вікон без нормування на токени; NTREX-варіант з нормуванням на `n` мови) і `per_token` (KL на токен).
- Вікна bootstrap: для wmtrev-корпусів `default_rng(11)` (SEED = B.SEED + 11), для NTREX `default_rng(0)` з двома послідовними `draws`; перевибірка моделей у `summarize` — `default_rng(11)`; 10000 бутстреп-вибірок.

## Результат (наш перерахунок)

| Міра | `surcharge_when_english_is_the_translation` | `surcharge_ntrex` | `rev_minus_half_of_ntrex` | `direction_effect_wmt18` | вердикт |
|---|---|---|---|---|---|
| `same_text` | +0.596764 [+0.448586, +0.726516] | +0.658454 [+0.506041, +0.791657] | +0.267538 [+0.183460, +0.351349] | +0.079957 [+0.008653, +0.143860] | лишається |
| `per_token` | +0.324254 [+0.240822, +0.414786] | +0.290878 [+0.166824, +0.417523] | +0.178815 [+0.135379, +0.226900] | −0.001540 [−0.068539, +0.060747] | лишається |

Додатково: `wmt18_english_original` = +0.638980 / +0.324527; `wmt18_english_translated` = +0.559023 / +0.326067; `rev_minus_ntrex` = −0.061689 / +0.033376; `rev18_minus_half_of_fwd18` = +0.239533 / +0.163803; `without_language` = «лишається» для кожної з п'яти мов в обох мірах.

## Порівняння з `direction.json`

Порівняно всі ключі `direction.json` (обидві міри, `by_language`, `by_model`, `without_language`, вердикти):
**0 розбіжностей > 1e-12; 0 структурних розбіжностей** (`n_diffs_gt_1e_12 = 0`, `diffs = []`).

Перевірка двох спірних меж, які знайшов аудит `main_8.tex`:

- `same_text.surcharge_when_english_is_the_translation.hi` = **0.7265161934** (точний збіг); у `main_8.tex` межа 0.72 походить із власної бутстреп-вибірки paper (`numbers_short.md`, 0.722), це не помилка (agy/ds_agy_18).
- `same_text.direction_effect_wmt18.hi` = **0.1438595777** (точний збіг); у `main_8.tex` 0.15 — власна вибірка paper (0.1451), не помилка (agy/ds_agy_18).

Тобто `direction.json` підтверджено повністю; закритий вердикт D-A11 не змінюється. Межі CI в `direction.json` і в тексті paper можуть трохи відрізнятися через власний seed бутстрепу paper (`numbers_short.md`); точки/вердикти збігаються.
