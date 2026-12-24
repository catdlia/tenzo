# fix: передача роботи, 23.12, 23:06

Правила: `PLAN.md` (після даних не міняти, лише датовані поправки). Результати: `first/FIRST.md`. Коротко: `BRIEF.md`.

## 1. Перевірка інструмента (CPU Kaggle) — уже ЙДЕ
- Ядро `catdlia/tenzo-fix-tool`, версія 1, запущене 23.12 о 20:44, о 23:05 було RUNNING, ліміт 30000 с. Другого не запускай, доки це не скінчиться: `kaggle kernels status catdlia/tenzo-fix-tool`.
- Забрати: `kaggle kernels output catdlia/tenzo-fix-tool -p НОВИЙ_ПОРОЖНІЙ_КАТАЛОГ`.
- **Успіх:** статус COMPLETE і в `result.json` три `true`: `order`, `eurollm_line_as_in_readme`, `server_used_the_plan`; `completion` — осмислений текст. Поруч `tool.txt`, `llama.plan`, `server.log`; час: `tool_s`, `elapsed_s`.
- **Впало:** причина в кінці журналу ядра. Виправ `docs/KV_PLAN.md`, `python/tenzo/kv/plan.py` або `notebooks/kaggle_fix_tool.py` (він бере з README рівно три блоки коду за порядком). Тести: `PYTHONPATH=python:scripts python3 -m pytest -q python/tests/test_kv_plan_tool.py`. Коміт і push, потім `python3 scripts/kaggle_push.py notebooks/kaggle_jobs/fix_tool.json --dir НОВИЙ_КАТАЛОГ`: ядро бере поточний HEAD з GitHub.
- «Maximum batch CPU session count» — усі 5 сесій зайняті, чекати.
- README каже `git clone` без гілки, а інструмент лише в `claude/2026-12-22-fix`: до злиття в master (вирішує власник) команди README в рецензента не спрацюють. Ядро саме переходить на потрібний коміт, тож цього НЕ перевіряє.
- **24.12, 02:20 (поправка):** перший запуск скінчився ERROR близько 5-ї години. Інструмент пройшов (Qwen3-0.6B: FORECAST 86 %, порядок FORECAST→PLAN→CHECK, рядок EuroLLM збігся дослівно), двигунова частина впала з двох причин llama.cpp 1.2.0 (7b923e60): типовий порт сервера вже 9931, а не 8080, і зміна «logs: reduce» ховає INFO-рядки бібліотеки за типовою verbosity — рядок патча «per-layer cache types» не друкується без `-lv 4`. Обидві причини відтворені локально на тому ж коміті з патчем (2-шарова модель) і там же перевірено виправлення. Виправлено: README і RUN-рядок інструмента дають `-lv 4`, ноутбук бере порт із рядка `listening on ...` у server.log. Друга спроба — тим самим ядром, воно бере новий коміт із GitHub.
- **24.12, 07:38 (успіх, спроба 2):** ядро COMPLETE за 18609 с (інструмент 17855 с), усі три перевірки true, completion « Paris. The capital of Germany is Berlin», сервер узяв план (per-layer, кеш 308 MiB). Артефакти і опис обох запусків: `results/2026-12-22_fix/tool_check`. Рядок «перевірено» у `docs/KV_PLAN.md`, коротко в `BRIEF.md`.

## 2. F-T16: калібрування без слов'янських мов
- **Salamandra-2B** рахується на tenzo-l4 сама (tmux `fixtail`, `vm/sala_tail.sh`). Кінець: рядок `F-T16 DONE` або `F-T16 FAILED` у `~/fix/queue.log`. Дані: `~/fix/out/salamandra-2b/` (`sens_ntrex_{deu,tur,ell}.csv`, `far.json`, `far_*.csv`). Машину видаляють 24.12 близько 16:30 **разом із диском**. Забрати до того: `rsync -a tenzo-l4:fix/out/ ~/tenzo-refs/fix-raw/l4/` (агент на OpenCode машину не чіпає, це для big або координатора).
- **EuroLLM-1.7B:** ядро `catdlia/tenzo-fix-euro-simple` (з 16:24, RUNNING; спершу NTREX, потім FLORES). З виходу взяти `far_*`, `mix_*`, `simple_*`.
- Скопіювати обидва в `data/<модель>/` і порахувати: `PYTHONPATH=python python3 scripts/kv_alloc_mix.py --data results/2026-12-22_fix/data --tag far` (для F-T15 з EuroLLM — `--tag mix`).
- **Вердикт** лише за ≥4 моделями, головне число `W4 − E`: суміш краща, якщо верхня межа t-інтервалу < 0; не гірша за свою мову, якщо верхня межа `W4 − Xq` < 0.05. NTREX і FLORES окремо.
- Поки дві моделі (Llama-3.2-1B, Qwen3-1.7B): `W4 − E` −0.105 NTREX, −0.098 FLORES. Critic перерахував, збіг.

## 3. Чого НЕ доведено
- Що інструмент працює з порожнього каталогу на справжній моделі: до кінця п. 1.
- F-T16 загалом: дві моделі — опис, не вердикт. «Англійська найгірша» — НЕПРАВДА як правило: у Qwen3 сама грецька гірша за неї.
- План розміру рецепта для Qwen3-4B (F-T18): лише обіцянка 11.6 %, справжньої KL немає.
- «План кращий за q5_0 в llama.cpp» — лише в родині Qwen3. Granite в рушії не поміряно; EuroLLM — ні (Л6 не виконано).
- Користь на завданні: не показана. Бюджети 3 і 4 та M1–M4 не рахувались. Одне обертання (seed 0).
- Л4 не виконано (українська 76 % замість 80 %).
- Різниці, менші за ~0.04 ln KL в одній мові й моделі, не коментувати.
