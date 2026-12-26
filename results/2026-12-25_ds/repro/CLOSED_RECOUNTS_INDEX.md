# Зведений реєстр незалежних перерахунків і заготовок (26.12.2026)

Гілка `agent2/2026-12-25-ds`. Закриті дані для перерахунків: `origin/claude/2026-12-22-bits` @
`6b384dbfb911db26d3fd23abeb8b9fc57b3cccb0` (якщо в рядку не вказано інший коміт джерела). Усі перерахунки
нижче — власним кодом із сирих CSV/`git show`, без імпорту `bits_support.py` / `bits_analyze.py` /
`bits_da*.py`; числа спочатку пораховані, потім порівняні із закритим JSON.

Позначення: `0` у колонці розбіжностей = 0 розбіжностей точкових чисел > `1e-12` і 0 структурних
(відмінності меж CI через інший seed бутстрепу позначені окремо, це не розбіжності точок/вердиктів).

## 1. Закриті перерахунки

| # | Що перераховано | Закритий JSON | Коміт перерахунку | Скрипт | Команда | Розбіжностей | Хто рахував |
|---|---|---|---|---|---|---|---|
| 1 | D-A7, `gguf.json` (+ колонка `r` у `tab_text_cost.tex`) | `gguf.json` | `a8b10a5e` | `results/2026-12-25_ds/da7_and_siblings/recount_da7_siblings.py` | `systemd-run --user --scope -q -p MemoryMax=4G python3 results/2026-12-25_ds/da7_and_siblings/recount_da7_siblings.py` | **0** (усі поля; `r` 7/7 значень) | ds |
| 2 | D-A11, напрямок перекладу | `direction.json` | `cdb3f60e`, `0b4cae08` | `results/2026-12-25_ds/da11_direction/recount_da11.py` | `systemd-run --user --scope -q -p MemoryMax=4G python3 results/2026-12-25_ds/da11_direction/recount_da11.py` | **0** (>1e-12 і структурних; 0 `diffs`) | ds |
| 3 | D-A12, Q4_K_M «брати» | `da12_q4km.json` | `498a99ee` | `results/2026-12-25_ds/da12/recount_da12.py` | `python3 results/2026-12-25_ds/da12/recount_da12.py` | **0** (усі 3 пари, точки й межі до `1e-12`) | ds |
| 4 | D-A13, Llama-2 + третя мова BgGPT | `da13_cache.json`, `da13_weights.json` | `980c49c2` (agy) | `results/2026-12-24_agy/critic/recount_da13.py` | `python3 results/2026-12-24_agy/critic/recount_da13.py` | **0** точкових (`0.000`; межі ≤ `0.003` через інший seed) | agy |
| 5 | D-A13, те саме | `da13_cache.json`, `da13_weights.json` | `495b7233` | `results/2026-12-25_ds/da13/recount_da13.py` | `python3 results/2026-12-25_ds/da13/recount_da13.py` | **0** >1e-12 (макс. `5.0e-7` лише округлення JSON; межі ≤ `0.00665`) | ds |
| 6 | D-A14, друга німецька адаптація Occiglot | `da14_control.json` | `a14be763` (agy) | `results/2026-12-24_agy/critic/recount_da14.py` | `python3 results/2026-12-24_agy/critic/recount_da14.py` | **0** точкових (`0.000`; межі ≤ `0.002`, seed 42/0) | agy |
| 7 | D-A14, те саме | `da14_control.json` | `1c3e9ba0` | `results/2026-12-25_ds/da14/recount.py` | `python3 results/2026-12-25_ds/da14/recount.py` | **0** >1e-12 (макс. `4.6e-7`; межі ≤ `0.0065`) | ds |
| 8 | D2, 9 і 11 пар (NTREX, кеш) | `d2_eleven.json` (і 9-парний знімок) | `388ee926` | `results/2026-12-25_ds/d2_eleven/recount_d2.py` | `python3 results/2026-12-25_ds/d2_eleven/recount_d2.py` | **0** для 9 і 11 пар (усі `by_pair`, `did`, `drop`, вердикти) | ds (agy підтвердив) |
| 9 | `cache_siblings.json` | `cache_siblings.json` | `a8b10a5e` | `results/2026-12-25_ds/da7_and_siblings/recount_da7_siblings.py` | `systemd-run --user --scope -q -p MemoryMax=4G python3 results/2026-12-25_ds/da7_and_siblings/recount_da7_siblings.py` | **0** (усі пари/корпуси) | ds |
| 10 | `weights_siblings*.json` (4B/9B/7B) | `weights_siblings.json`, `weights_siblings_9b.json`, `weights_siblings_7b.json` | `a8b10a5e` | `results/2026-12-25_ds/da7_and_siblings/recount_da7_siblings.py` | `systemd-run --user --scope -q -p MemoryMax=4G python3 results/2026-12-25_ds/da7_and_siblings/recount_da7_siblings.py` | **0** (7B — спільні ключі; `ces`/`tur` є лише на 6b і збігаються з `weights_control_7b`) | ds |
| 11 | `weights_control_7b.json` (E17/E17a) | `weights_control_7b.json` | `88b6fadb` | `results/2026-12-25_ds/da_controls/recount_controls.py` | `systemd-run --user --scope -q -p MemoryMax=4G python3 results/2026-12-25_ds/da_controls/recount_controls.py` | **0** | ds |
| 12 | `weights_base_7b.json` (who-pays, ваги 7B) | `weights_base_7b.json` | `88b6fadb` | `results/2026-12-25_ds/da_controls/recount_controls.py` | `systemd-run --user --scope -q -p MemoryMax=4G python3 results/2026-12-25_ds/da_controls/recount_controls.py` | **0** (усі ключі) | ds |
| 13 | `nbsp_check.json` (22 набори × 2 метри) | `nbsp_check.json` | `88b6fadb` | `results/2026-12-25_ds/da_controls/recount_controls.py` | `systemd-run --user --scope -q -p MemoryMax=4G python3 results/2026-12-25_ds/da_controls/recount_controls.py` | **0** (усі 22 набори) | ds |
| 14 | `d2_beside.json` (D2-підмножини, WMT 8 пар, who-pays siblings 4B/9B/7B) | `d2_beside.json` | `88b6fadb` | `results/2026-12-25_ds/da_controls/recount_controls.py` | `systemd-run --user --scope -q -p MemoryMax=4G python3 results/2026-12-25_ds/da_controls/recount_controls.py` | **0** (усі 40 ключів; NTREX — закритий 9-парний знімок, WMT — 8 пар) | ds |
| 15 | D-A16, перша база (`Llama-3.2-1B`, сирі CSV @`4c92d71e`) | `results/2026-12-22_support/da16/verdict.json` @`8b607266` | `c5fb0d83` | `results/2026-12-25_ds/da16/recount_da16_first_base.py` | `systemd-run --user --scope -q -p MemoryMax=4G python3 results/2026-12-25_ds/da16/recount_da16_first_base.py` | **0** (E/E_ukr/E_bul/N_uk/E−max|N|, усі контрасти й вердикти; `N_bg` core — знак протилежний через `l1="ukr"`, abs/вердикт ті самі) | ds; потрійно підтверджено `core @8b607266`, `paper @cf91e57f`, `ds @c5fb0d83` |

Короткі відповіді/деталі: `results/2026-12-25_ds/{da7_and_siblings,da11_direction,da12,da13,da14,d2_eleven,da_controls}/RECOUNT.md`.
D-A16 перша база: `results/2026-12-25_ds/da16/RECOUNT_FIRST_BASE.md` + `recount_first_base.json`; вердикт
**«повторено в контрольованому навчанні»** на ntrex, wmt24pp і ntrexwq; `verify_da16_gates.py` реальний прогін 10/10 PASS
(selftest 25/25), `recount_da16.py` selftest 9/9. Рисунок: `results/2026-12-25_ds/figs/fig_da16_base1.{pdf,png}`.
Окремо: `d2_eleven.json` дає 11-парний NTREX `0.525978 [0.340368, 0.736921]`; закритий `d2_beside.json` —
9-парний знімок перед Llama-2 (`0.553987 [0.323250, 0.805501]`), WMT24++ 8 пар (`0.516165 [0.283626, 0.789880]`).

## 2. Заготовки перерахунків `da16..21` (синтетичні selftest-и; статус реальних даних)

Усі шість — власний код (без імпорту `scripts/bits_da*.py`); перевірені на синтетичних CSV у `/tmp/opencode`.
**Станом на 26.12 10:00:** D-A16 перша база (`Llama-3.2-1B`) **відкрита й перерахована** (§1 #15, ds `c5fb0d83`,
потрійне підтвердження core/paper/ds); друга база Qwen3-1.7B ще не відкривалася. **D-A17 закрито `core @4ee1d1ae` як
«не виміряно»**: bf16-запобіжник на `gemma-2-9b-it` дав `u16 0.40×`, `u8 1.73×` поза `[0.75,1.35]`; legacy32 для
генерації коштує ≈172 units при межі 35; діагностика ds `c5fb0d83` (`results/2026-12-25_ds/da17/BF16_SAFEGUARD_DIAGNOSIS.md`,
`diagnose_guard.py` 13/13, `guard_outlier_sweep.py`) вади коду не знайшла, межі не змінювалися. Реальні дані
D-A18/D-A19/D-A20/D-A21 не відкривалися.

| Задача | Скрипт-заготовка | Selftest заготовки (у `recount_all_selftests.py`) | Додаткові selftest-и коду | Статус реальних даних |
|---|---|---|---|---|
| D-A16 | `results/2026-12-25_ds/da16/recount_da16.py` (і `recount_da16_first_base.py`) | 9/9 PASS | `scripts/bits_da16.py selftest` 36/36 (`da16/SELFTEST.md`) | перша база відкрита й перерахована; друга база не відкривалася |
| D-A17 | `results/2026-12-25_ds/da17/recount_da17.py` (і `diagnose_guard.py`) | 12/12 PASS | `scripts/bits_da17.py selftest` 80/80 (`da17/SELFTEST.md`, `SELFTEST_TF514.md`) | закрито `core @4ee1d1ae` як «не виміряно»; вади коду не знайдено |
| D-A18 / D-A19 | `results/2026-12-25_ds/da18_da19/recount_da18_da19.py` | 13/13 PASS | `scripts/bits_da18_da19.py selftest` 31/31 (`da18_da19/SELFTEST.md`) | не відкривалися |
| D-A20 | `results/2026-12-25_ds/da20/recount_da20.py` | 11/11 PASS | `scripts/bits_da20.py selftest` 16/16; `da20/test_kaggle_da20.py` 40/40 (`da20/SELFTEST.md`, `DRYRUN.md`) | не відкривалися |
| D-A21 | `results/2026-12-25_ds/da21/recount_da21.py` | 10/10 PASS | `scripts/bits_da21.py selftest` 11/11 (`da21/SELFTEST.md`); `tokenizer_parity.json` | не відкривалися |

## 3. Сліпі перевірники гейтів (без друку чисел; реальні дані не відкривалися)

| Задача | Скрипт | Аргументи | Selftest | Статус реальних даних |
|---|---|---|---|---|
| D-A9 | `results/2026-12-25_ds/da9/verify_da9_gates.py` | `--dir <MODEL>.cuda` `[--smoke]`, або `selftest` | 17/17 PASS | не відкривалися (лише `meta.json` + розмір/заголовок/кількість рядків CSV; KL не читаються/не друкуються) |
| D-A20 | `results/2026-12-25_ds/da20/verify_da20_gates.py` | `--dirs llama-3.1-8b=DIR,pllum-8b=DIR,krikri-8b=DIR`, або `selftest` | 16/16 PASS | не відкривалися (лише гейти; KL/`did`/`delta` не друкуються) |
| D-A17 | `results/2026-12-25_ds/da17/verify_da17_gates.py` | `--root DIR --pair {7b,9b,4b,llama2} [--split devtest] --flores-dir DIR [--power PATH]`, `--probe-root DIR --pair ... --flores-dir DIR`, або `selftest` | 25/25 PASS | переклади не відкривалися; D-A17 закрито `core @4ee1d1ae` як «не виміряно» (лише гейти; KL/`did`/ratio/`chrF` не друкуються) |
| D-A18 / D-A19 | `results/2026-12-25_ds/da18_da19/verify_da18_da19_gates.py` | `da18 --dirs pretrained=DIR,instruct=DIR,mamaylm-9b=DIR,bggpt-9b=DIR`; `da19 --manifest PATH [--pair 7b|9b]`; або `selftest` | 32/32 PASS | не відкривалися (гейти D-A18 A100; D-A19 7B rot 1,2 на L4; 9B rot 0–2 на A100; KL/NLL не друкуються) |
| D-A21 | `results/2026-12-25_ds/da21/verify_da21_gates.py` | `--dirs qwen3-8b=DIR,qwen3-8b-de=DIR,qwen3-8b-fr=DIR [--ids-root ROOT]`, або `selftest` | 20/20 PASS | не відкривалися (лише гейти; KL/`did`/ratio/NLL-числа не друкуються) |

Додано 26.12 (задача 1Б, `ds_agy_24`): `results/2026-12-25_ds/da16/verify_da16_gates.py` — сліпий перевірник
гейтів D-A16 (`--base-dir DIR --runs UK-1=DIR,... [--base ...] [--probe-train-meta PATH]`, `selftest` 25/25);
на момент додавання реальні дані D-A16 не відкривалися; 26.12 перша база відкрита й перевірена (реальний прогін PASS 10/10, див. §1 #15); KL/`did` не друкуються.
Додано 26.12 (`ds_agy_26`): сліпі перевірники D-A17 (25/25), D-A18/D-A19 (32/32), D-A21 (20/20) — реальні дані
не відкривалися; плюс read-only сканер гігієни `paper/latex/`: `results/2026-12-25_ds/repro/scan_paper_release_hygiene.py`
→ `PAPER_HYGIENE.md` (0 критичних, попередження: 86 коментарів із нотатками/шляхами, 21 файл не з `main_8.tex`,
1 стандартний email у `UPSTREAM_ACL_README.md`).

## 4. Зведений запуск selftest-ів

`results/2026-12-25_ds/recount_all_selftests.py` (CPU, `/tmp/opencode`): після підключення
`da16/verify_da16_gates.py`, `da17/verify_da17_gates.py`, `da18_da19/verify_da18_da19_gates.py` і
`da21/verify_da21_gates.py` — **15/15 PASS**; повний журнал у `results/2026-12-25_ds/SELFTEST_ALL.md`.
