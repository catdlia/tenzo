# Стан на 24.12 (великі моделі)

Машину tenzo-l4 видаляють разом із диском близько 16:30 24.12. Усе потрібне має бути тут або в `~/tenzo-l4-sync/` (копія: `big/`, `long/`, `fix/`, `extra/`; відповіді fix також у `~/tenzo-refs/fix-raw/l4/`). Ваги моделей, середовища й тексти корпусів не копіювалися.

- У git: `data_7b/`, `wq_7b/`, `card_l4/`. Копію з машини звірено о 15:58 24.12; `big/out` і `big/out_wq` збігаються за sha256.
- Не зведено: Phi-4-mini і Falcon3-3B WMT24++, Qwen3-8B NTREX. Сирі рядки: `~/tenzo-l4-sync/big/out/`. Зведення: `PYTHONWARNINGS=ignore ../untitled/.venv/bin/python scripts/big_seven_collect.py ~/tenzo-l4-sync/big/out`.
- На Modal нічого мого не працює, нових запусків не робити: моя частка грошей вичерпана.
- Правила: коміти без згадок про AI, у git лише CSV, meta і json, master не чіпати, paper/ не редагувати.
