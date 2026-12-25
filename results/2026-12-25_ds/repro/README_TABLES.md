# Відтворення таблиць статті з наших сирих CSV

26.12.2026, гілка `agent2/2026-12-25-ds`. Усі шляхи нижче існують або в цій гілці, або в зазначеній
гілці `origin/...`; перевірка: `git ls-tree -r --name-only <branch> <path>`. Пакет для рецензента:
`origin/agent2/2026-12-24-agy:release/pkg_src/reproduce.py` + `release/expected_numbers.json` (271 перевірка,
усі поля звіряються з `release/pkg_src/reproduce.py`; `release/sources.json` фіксує коміти й джерела).

## Джерела сирих сум

- Кеш, 8 мов, NTREX/WMT24++: `results/2026-12-22_support/data/<model>.legacy32/windows.csv`
  (гілка `claude/2026-12-22-bits`; у нашій гілці дані присутні).
- Симулятор ваг: `results/2026-12-22_support/wq_siblings/`, `wq_da13/`; сирий кеш D-A13:
  `results/2026-12-22_req/core_da13/{bits,wq}/` (гілка `claude/2026-12-19-colab`).
- D-A14 Occiglot: `results/2026-12-22_req/core_da14/bits/`; готові Bielik/LeoLM: support/data.
- Реальний GGUF `Q4_K_M` (D-A12): `results/2026-12-22_support/gguf_da12/<model>.cuda/ntrexgguf_<lang>.csv`
  (коміт `6b384dbf`).
- Бібліотека перевірки: `origin/agent2/2026-12-24-agy:release/pkg_src/README.md`;
  `release/pkg_src/reproduce.py` друкує `ID | Metric | Expected | Got | Match` для всіх 271 ID з
  `release/expected_numbers.json` (`A*`, `B*`, `V*`, `G*`, `E*`, `F*`, `H1`).

## Таблиця 1 (siblings) — `paper/latex/generated/tab_siblings.tex`

Генератор у гілці статті: `paper/scripts/build_table_siblings.py` (існує на
`origin/claude/2026-12-22-paper`), вхід `results/paper/sibling_table.json` і `results/paper/siblings_q4km.json` там само.
Наші незалежні команди з сирих CSV:

```bash
# кеш і ваги-симулятор (усі рядки таблиці, крім Q4_K_M)
python3 scripts/bits_support.py
python3 scripts/bits_weights.py siblings results/2026-12-22_support/wq_siblings 9b
python3 scripts/bits_weights.py siblings cache
python3 scripts/bits_gguf.py results/2026-12-22_support/gguf cuda   # формати llama.cpp (D-A7)
python3 scripts/bits_da13.py cache
python3 scripts/bits_da13.py weights results/2026-12-22_support/wq_da13
python3 scripts/bits_da14.py
# Q4_K_M (рядок 3 у кожній парі): незалежний перерахунок D-A12 з сирих CSV 6b384dbf
python3 results/2026-12-25_ds/da12/recount_da12.py
# незалежні перерахунки D-A13/D-A14 з тих самих сирих таблиць
python3 results/2026-12-25_ds/da13/recount_da13.py > /tmp/da13.json
python3 results/2026-12-25_ds/da14/recount.py > /tmp/da14.json
# рисунки з сирих даних
python3 results/2026-12-25_ds/figs/plot_da12.py
python3 results/2026-12-25_ds/figs/plot_da13.py
python3 results/2026-12-25_ds/figs/plot_da14.py
```
Очікувані значення точок/інтервалів звірено в `results/2026-12-25_ds/{da12,da13,da14}/RECOUNT.md`:
D-A12 0.175/0.414/0.846; D-A14 M1 1.008/0.920, M2 0.875/0.760, M0 −0.133/−0.159.

## Таблиця 2 (text cost / weights) — `paper/latex/generated/tab_text_cost.tex`

Генератор: `paper/scripts/build_table_text_cost.py` (гілка статті), вхід — `results/paper/recount_gguf.txt`.
Наші сирі команди: `scripts/bits_weights.py`, `scripts/bits_gguf.py`, `scripts/bits_gguf_beside.py`,
`scripts/bits_small_error.py`; `scripts/bits_support.py` (A/B серії). У `release/expected_numbers.json`
це ID `G1`–`G19` і `V1`–`V5`; еталонний запуск:
`cd release/pkg_src && python3 reproduce.py` (після `pip install -r requirements.txt`), або
`python3 scripts/bits_gguf.py --help` для окремих прогонів. У нашій гілці всі перелічені скрипти існують.

## Решта таблиць і чисел

- `tab_summary.tex`, `tab_langs.tex`, `tab_models.tex`, `grid_on/off_*`: генератор
  `paper/scripts/build_paper_assets.py` (гілка статті) з `results/paper/numbers_v2.json`; сирі числа
  дають команди `scripts/bits_support.py`, `scripts/bits_weights.py`, `scripts/bits_gguf.py`,
  `scripts/bits_da13.py`, `scripts/bits_da14.py`, а також `release/pkg_src/scripts/section_{ab,cd,e,fg}.py`.
- Рисунки 1–2: `release/pkg_src/scripts/plot_fig_surcharge.py`,
  `plot_fig_who_pays.py`, `paper/scripts/plot_paper_figures.py`; наші рисунки D-A12/13/14 і
  sibling/cache-vs-weights — `results/2026-12-25_ds/figs/plot_*.py`.
- D-A16 (даних ще немає): `results/2026-12-25_ds/da16/recount_da16.py` (власний перерахунок, не імпортує
  `scripts/bits_da16.py`) і шаблон `results/2026-12-25_ds/figs/plot_da16_template.py`.
- Перевірка наявності шляхів (26.12): `scripts/bits_{support,weights,gguf,gguf_beside,small_error,da13,da14,da16,da20,da21}.py`
  є в цій гілці; `paper/scripts/*`, `release/pkg_src/*`, `release/expected_numbers.json`,
  `release/sources.json` є на `origin/claude/2026-12-22-paper` і `origin/agent2/2026-12-24-agy`.
