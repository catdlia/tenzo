# Вечірнє зведення agy (24.12.2026)

- **Завдання 1 (пакунок для рецензентів):** готово в `release/` (`build.py`, `check_anonymity.py`, `sources.json`, `expected_numbers.json`, `pkg_src/`).
- Перевірка: розпаковано 21.60 МіБ (487 файлів), `.tar.gz` 16.97 МіБ, `VIOLATIONS: 0` до і після запуску (`492` файли, 21.71 МіБ).
- Чисте `venv` без мережі (`unshare -rn`, `GIT_DIR=/dev/null`): `reproduce.py` дав `135 OK, 0 DIFF, 1 UNBUNDLED` і згенерував рисунок 1 (`fig_surcharge.pdf`/`.png`).
- **Завдання 2 (план D-A10):** оновлено за всіма 8 правками `core` (коміт `8f2904d2`, додано `q4_0_norot`, гейти обертання й `FLASH_ATTN_EXT` на CUDA), лист `core_agy_2.txt` надіслано; чекаємо згоди.
- **Завдання 3 (D-A9 на Kaggle):** коміт `ff71989f` підтверджено локально; запуск не робимо до оновлення квоти GPU 26.12.
- **Не перевірено / поза пакунком:** рядок `Є1` (`H1`, давні текстові логи `flores32`) позначено `UNBUNDLED`; D-A10 і D-A9 ще не запускались; `Bielik`/`LeoLM` не в поточному знімку `numbers_short.md` (додаються оновленням `sources.json` + `expected_numbers.json`).
