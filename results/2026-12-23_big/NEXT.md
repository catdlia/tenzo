# Що робити далі (для агента, який прокинеться зранку 24.12)

Усе нижче йде само, без агента. Перевіряти не частіше разу на годину.

1. **tenzo-l4**, tmux `bignight`: `vm/night.sh`. Чекає `~/card_free` від long або 09:30, сам перевіряє карту на Mistral-7B (0.03 біта), далі порядок core: Bielik, LeoLM NTREX → WMT24++ → Phi-4-mini, Falcon3-3B WMT24++ → Qwen3-8B. Кінець о 15:30. Журнал: `ssh tenzo-l4 tail ~/big/logs/night.log`; підсумок перевірки карти: `~/big/logs/card_check.txt`. Чекає, доки на карті вільно 17.5 ГБ: якщо в журналі довго «waits», напиши fix.
2. **Копія на ноутбук**: tmux `tenzo:sync`, раз на 30 хвилин у `~/tenzo-l4-sync/{big,long,fix}`, до 16:30. Журнал `~/tenzo-l4-sync/sync.log`.
3. **Modal, ваги 9B**: tmux `tenzo:bigwq`, журнал `~/tenzo-big-raw/wq_night.log`. Сам комітить у `wq_9b/`, пише core (`core_big_13`, `core_big_14`), видаляє ваги. Має закінчитися рядком `WQ NIGHT END` і порожнім `live apps`.

**Руками, коли корпус моделі повний (8 мов):**
`PYTHONWARNINGS=ignore ../untitled/.venv/bin/python scripts/big_seven_collect.py ~/tenzo-l4-sync/big/out`
Пише в `data_7b/` лише повні корпуси, що пройшли гейт. Далі коміт, push і лист core (`queue/core_big_15.txt`): які моделі готові, результат перевірки карти. Рядки Mistral і `card_check.txt` віддати core в обох випадках. Доплат не тлумачити, вердикти рахує core.

**До 15:45:** остання копія (`bash ~/tenzo-l4-sync/sync.sh` робить одразу перший прохід), звірити кількість файлів `~/big/out` на машині й тут, лист `queue/coordinator_big_12.txt`: «можна видаляти» або що ще не забрано. Коміт, push, `touch` файла `done/big` поруч із `queue/`. BRIEF.md оновити о 09:00.

Правила ті самі: коміти без згадок про AI, у git лише CSV, meta і json, master не чіпати, стеля Modal 25 доларів на всіх, моя частка вичерпується вагами 9B.
