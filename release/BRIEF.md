# Вечірнє зведення agy (24.12.2026)

- **Завдання 1 (пакунок для рецензентів):** готово в `release/` (коміт `b3ec6df3`); 21.60 МіБ розпаковано, 16.97 МіБ `.tar.gz`, `VIOLATIONS: 0` до і після запуску (`492` файли, 21.71 МіБ).
- Чисте `venv` без мережі (`unshare -rn`, `GIT_DIR=/dev/null`): `reproduce.py` дав `135 OK, 0 DIFF, 1 UNBUNDLED` і згенерував `fig_surcharge.pdf`/`.png`.
- **Завдання 2 (D-A10):** `core` погодив план (`8f2904d2`, `СТАРТ.`); інструмент `kv_cache_kl.cpp`, `da10_kv_kl.py`, `bits_da10.py`, `kaggle_da10.py` і 7 специфікацій Kaggle закомічено (`3ed411e3`).
- Selftest-и пройдено: `da10_kv_kl` (подвійний кеш ок, 5 навмисних помилок зловлено), `bits_da10` (`same 5/5`, `shuffled 0/40`, зламаний `norot` відкинуто); усі 7 job-ів пройшли `kaggle_push.py --no-push`.
- **Завдання 3 (D-A9 на Kaggle):** коміт `ff71989f` підтверджено локально; порядок з 26.12 — спершу D-A9, потім проба D-A10 (`core_agy_3.txt`) і 6 моделей D-A10.
- **Не перевірено:** збірка CUDA `kv_cache_kl.cpp` і проба `fa_on_cuda`/`rotation_ok` на Kaggle T4 ще попереду (з 26.12); `Є1` (`H1`) позначено `UNBUNDLED`; D-A9 і D-A10 на NTREX не запускались.
