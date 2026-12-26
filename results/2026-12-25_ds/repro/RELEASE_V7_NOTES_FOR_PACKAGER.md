# Release v7: короткий чек-лист збирачу

Джерела (read-only, не змінювати `release/` цим агентом): `bits @ 6b384dbf` (повний `6b384dbfb911db26d3fd23abeb8b9fc57b3cccb0`), `paper @ 0d9f2d23`. Деталі: `RELEASE_V7_SPEC.md`, `release_v7_manifest.json`, `expected_numbers_v7_additions.json`, перевірка `test_release_v7_pool_a.py` (26/26 PASS).

1. **pins у `sources.json`**: `bits` 1370bd02 → `6b384dbfb911db26d3fd23abeb8b9fc57b3cccb0`; `bits_da11` можна лишити/теж поставити; `paper` → `0d9f2d23`. `paper@0d9f2d23`: прибрано подвійне округлення — `Mistral WMT24++ DE` тепер **−0.49** (було −0.48), `Q4_K_M Gemma-3-4B TR` **+0.04 → +0.03**; `sibling_table.json` і `siblings_q4km.json` мають **6 знаків** (не округлювати їх до 2 перед таблицею/JSON!); D-A11 у `main_8.tex` тепер 0.73 і 0.14.
2. **datasets**: додати `weights_gguf_da12` (`src results/2026-12-22_support/gguf_da12`, `dst weights/gguf_da12`, filter `gguf`, 42/42 файли) і `weights_wq_da13` (`src .../wq_da13`, `dst weights/wq_da13`, filter `wq_siblings`, 29 з 31 файлу). `cache_support` після підняття pin сам додає 5 моделей (10 файлів: windows.csv+meta.json): `qra-7b`, `leolm-llama2-7b`, `llama-2-7b`, `bggpt-7b`, `occiglot-7b`. Разом нових файлів: 147 усього / 81 експортовано (1.857 MiB).
3. **`meta_bul.json`**: у `wq_da13` є 2 файли `meta_bul.json` (`bielik-7b.legacy32`, `leolm-7b.legacy32`); чинний фільтр `wq_siblings` їх **не копіює** (лишає 26 CSV + 3 `meta.json` = 29). Числам вони не потрібні; якщо хочете їх у пакеті — розширити фільтр і санітизацію, інакше лишити поза пакетом (як у manifest).
4. **Pool A exclude-список (щоб лишилось рівно 19, а не 22/20/21)**: `metrics_core.pool_a_cells` зараз бере неадаптовані моделі; додати явні виключення:
   `llama-2-7b-hf` (dir `llama-2-7b.legacy32`), `occiglot-7b-de-en` (dir `occiglot-7b.legacy32`), **`qwen3-8b-base`** (dir `qwen3-8b.legacy32` — з'явився в `cache/b1@6b384dbf`, його не було у v6!) + явно адаптовані `qra-7b`, `leo-hessianai-7b` (dir `leolm-llama2-7b.legacy32`), `bggpt-7b-instruct-v0.2` (dir `bggpt-7b.legacy32`). До явних excludes: 22, після: **19** і той самий набір, що на `1370bd02` (v6). Також у `section_e._load_p2_map` додати перевірку існування `tokens_summary.csv` (у нових моделей його немає); E8 лишається 9/8 пар (чутливість для 11 пар не рахувалась).
5. **5 HF-ліцензій (read-only картки, 26.12.2026)** — додати в `DATA_AND_MODEL_LICENSES.md`:
   - `OPI-PG/Qra-7b` @ `638ecc88465b01129541b97df38a6467c256d963` — `llama2` (YAML `license: llama2`, LLama 2 Community License);
   - `LeoLM/leo-hessianai-7b` @ `88c5ac07006ea8f1b5d10aa4f03f0d624dd27e56` — `llama2` (YAML поля немає; текст: Llama-2 community license);
   - `INSAIT-Institute/BgGPT-7B-Instruct-v0.2` @ `27d7711b0afb0aa2d5edb6a0b5780aff371b662a` — `apache-2.0`;
   - `occiglot/occiglot-7b-de-en` @ `38ade6647746e49e5ac9c1075dda757f19bdb5f0` — `apache-2.0`;
   - `NousResearch/Llama-2-7b-hf` @ `8efe6c9b93655b934e27bd9981e3ec13e55aee9d` (база Llama-2) — `llama2` (YAML license немає, gated; текст: Meta Llama 2 license).
   У нотатці замінити «updated 9-pair/8-pair D2» на 11-pair NTREX / 8-pair WMT24++.
6. **WMT18/20/23** (корпуси `cache/direction_rev` D-A11, вже в пакеті; додати рядки ліцензій з посиланнями, джерело — sacrebleu test sets, free for research use, тексти належать видавцям):
   - WMT18: https://www.statmt.org/wmt18/translation-task.html
   - WMT20: https://www.statmt.org/wmt20/translation-task.html
   - WMT23: https://www.statmt.org/wmt23/translation-task.html
7. **expected_numbers**: до `release/expected_numbers.json` внести/замінити ID з `results/2026-12-25_ds/repro/expected_numbers_v7_additions.json` (94 записи: `E7` 5 — 11 пар NTREX `0.526 [0.340,0.737]`, drop `0.311`, n=11; `E22` 23, `E23` 8, `E24` 16, `E25` 17, `E27` 25). Відкриті пункти в полі `open_items`: E7_ng/E7_l_nt (перерахувати або legacy), E8 без sens, E27 різниці 0.04/0.06/0.15 — paper-only (не в `da12_q4km.json`), E24 `without_english.two German.deu` у JSON має протилежний знак до тексту paper (конвенція Occiglot−LeoLM).
8. **Після збірки**: `python3 release/build.py --out ... --archive ...`, потім `release/check_anonymity.py` (нові meta санітизуються; перевірити, що `qwen3-8b`/нові моделі в Pool A не потрапили, A1–A13/G1–G19 не змінилися), офлайн `reproduce.py`, розмір < 50 MiB.
