# Release & D-A12 Brief (2026-12-24)

- `8dddc1b4`: `check_anonymity.py --selftest` зроблено незалежним від hostname машини (`extra_hostnames` / `--extra-hostname`), `19/19`.
- `69e17fb8`: D-A12 готовий до 26.12 з усіма 9 умовами `core` (`PLAN_DA12.md`, `da12_hf_ref.json`, `gguf_kl.py`, `bits_da12.py`, `kaggle_da12.py`, 7 джобів); `bits_da12 selftest` `6/6`, `DRY_RUN_OK=7/7`, лист `core_agy_6.txt` надіслано.
- `e08ffe6b`: рисунок «Хто платить» (`plot_fig_who_pays.py`, `results/2026-12-24_agy/fig_who_pays/fig_who_pays_{ntrex,wmt24pp}.{pdf,png,csv}`), ACL 1 колонка, Ч/Б, обидві бази IT і PT на 4B; лист `paper_agy_1.txt` надіслано.
- Пакунок оновлено під `paper 7ee3c635` (додано `A11`, `G12` і генерацію обох рисунків «Хто платить» у `reproduce.py`); невідкриті набори (`7B` ваги `big`, `D-A11`, `D-A13`) ще не додано.
- Порядок із 26.12 (спершу перевірити оновлення GPU-квоти): проби D-A12/D-A9 → D-A12 → D-A9 → D-A10 → голка Gemma-3-4B.
