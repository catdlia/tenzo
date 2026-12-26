# Зведений запуск усіх синтетичних selftest-ів

Скрипт: `results/2026-12-25_ds/recount_all_selftests.py` (CPU, `TMPDIR` — свіжий каталог у `/tmp/opencode`, `PYTHONDONTWRITEBYTECODE=1`; реальні дані D-A9/16/17/18/19/20/21 не відкриваються).

Команда запуску:
```
systemd-run --user --scope -q -p MemoryMax=4G python3 results/2026-12-25_ds/recount_all_selftests.py --log results/2026-12-25_ds/SELFTEST_ALL.md
```

Підсумок: **15/15 PASS**.

| # | selftest | команда | exit | результат | час, с | статус |
|---|---|---|---|---|---|---|
| 1 | `recount_da16` | `results/2026-12-25_ds/da16/recount_da16.py selftest` | 0 | `selftest RESULT: PASS (9/9 checks)` | 0.52 | **OK** |
| 2 | `recount_da17` | `results/2026-12-25_ds/da17/recount_da17.py selftest` | 0 | `selftest RESULT: PASS (12/12 checks)` | 0.09 | **OK** |
| 3 | `recount_da18_da19` | `results/2026-12-25_ds/da18_da19/recount_da18_da19.py selftest` | 0 | `selftest RESULT: PASS (13/13 checks)` | 0.67 | **OK** |
| 4 | `recount_da20` | `results/2026-12-25_ds/da20/recount_da20.py selftest` | 0 | `selftest RESULT: PASS (11/11 checks)` | 0.44 | **OK** |
| 5 | `recount_da21` | `results/2026-12-25_ds/da21/recount_da21.py selftest` | 0 | `selftest RESULT: PASS (10/10 checks)` | 0.42 | **OK** |
| 6 | `test_kaggle_da20` | `results/2026-12-25_ds/da20/test_kaggle_da20.py` | 0 | `RESULT: PASS (40/40 checks)` | 1.77 | **OK** |
| 7 | `verify_da20_gates` | `results/2026-12-25_ds/da20/verify_da20_gates.py selftest` | 0 | `selftest RESULT: PASS (16/16 checks)` | 0.49 | **OK** |
| 8 | `verify_da9_gates` | `results/2026-12-25_ds/da9/verify_da9_gates.py selftest` | 0 | `selftest RESULT: PASS (17/17 checks)` | 0.05 | **OK** |
| 9 | `verify_da16_gates` | `results/2026-12-25_ds/da16/verify_da16_gates.py selftest` | 0 | `selftest RESULT: PASS (25/25 checks)` | 0.98 | **OK** |
| 10 | `verify_da17_gates` | `results/2026-12-25_ds/da17/verify_da17_gates.py selftest` | 0 | `selftest RESULT: PASS (25/25 checks)` | 1.37 | **OK** |
| 11 | `verify_da18_da19_gates` | `results/2026-12-25_ds/da18_da19/verify_da18_da19_gates.py selftest` | 0 | `selftest RESULT: PASS (32/32 checks)` | 1.91 | **OK** |
| 12 | `verify_da21_gates` | `results/2026-12-25_ds/da21/verify_da21_gates.py selftest` | 0 | `selftest RESULT: PASS (20/20 checks)` | 0.95 | **OK** |
| 13 | `plot_da17_template` | `results/2026-12-25_ds/figs/plot_da17_template.py --selftest` | 0 | `wrote /tmp/opencode/tenzo_da17_plot_ar8pmtix/fig_da17_selftest.png` | 0.60 | **OK** |
| 14 | `plot_da20_template` | `results/2026-12-25_ds/figs/plot_da20_template.py --selftest` | 0 | `wrote /tmp/opencode/tenzo_da20_plot_mqtaip37/fig_da20_selftest.png` | 0.56 | **OK** |
| 15 | `plot_da21_template` | `results/2026-12-25_ds/figs/plot_da21_template.py --selftest` | 0 | `wrote /tmp/opencode/tenzo_da21_plot_8q84fah_/fig_da21_selftest.png` | 0.58 | **OK** |

Результати (рядки `RESULT`/`wrote`):

- **recount_da16**: `selftest RESULT: PASS (9/9 checks)`
- **recount_da17**: `selftest RESULT: PASS (12/12 checks)`
- **recount_da18_da19**: `selftest RESULT: PASS (13/13 checks)`
- **recount_da20**: `selftest RESULT: PASS (11/11 checks)`
- **recount_da21**: `selftest RESULT: PASS (10/10 checks)`
- **test_kaggle_da20**: `RESULT: PASS (40/40 checks)`
- **verify_da20_gates**: `selftest RESULT: PASS (16/16 checks)`
- **verify_da9_gates**: `selftest RESULT: PASS (17/17 checks)`
- **verify_da16_gates**: `selftest RESULT: PASS (25/25 checks)`
- **verify_da17_gates**: `selftest RESULT: PASS (25/25 checks)`
- **verify_da18_da19_gates**: `selftest RESULT: PASS (32/32 checks)`
- **verify_da21_gates**: `selftest RESULT: PASS (20/20 checks)`
- **plot_da17_template**: `wrote /tmp/opencode/tenzo_da17_plot_ar8pmtix/fig_da17_selftest.png`
- **plot_da20_template**: `wrote /tmp/opencode/tenzo_da20_plot_mqtaip37/fig_da20_selftest.png`
- **plot_da21_template**: `wrote /tmp/opencode/tenzo_da21_plot_8q84fah_/fig_da21_selftest.png`

Синтетичні PNG/PDF шаблонів створюються в `/tmp/opencode/tenzo_da*_plot_*`; у репозиторій не комітяться. `TMPDIR` тимчасового запуску видаляється після завершення.
