# Незалежний перерахунок закритих control/beside JSON (D-A6/D-A7/D2/who-pays)

Джерело: `origin/claude/2026-12-22-bits` @ `6b384dbf` (сирі CSV `results/2026-12-22_support/{wq_siblings,data,gguf,wq}/*`, `pairs.csv`, `ids_meta.json` chars/windows).
Скрипт: `recount_controls.py` (лише `git show`; **не імпортує** `bits_support.py`/`bits_analyze.py`; власні `b_at`, `delta16`, `order`, `boot/d2`, `control/split`, bootstrap `ci`).
Запуск: `systemd-run --user --scope -q -p MemoryMax=4G python3 results/2026-12-25_ds/da_controls/recount_controls.py` → `recount_result.json`.

**Точні імена закритих файлів у `results/2026-12-22_support/`:** окремого `who_pays.json` немає. Закриті who-pays дані лежать у:
- `weights_base_7b.json` — who-pays для ваг 7B проти бази Mistral (`PL/DE cheaper/dearer`, `mean cheaper/dearer`, `share cheaper`, `UK`, `KL16 ratio`);
- блоках `siblings 4b/9b/7b` у `d2_beside.json` — сирий who-pays для кешу (4B, 9B, 7B, обидва корпуси: `taught_language_became_cheaper`, `the_same_language_became_dearer_in_the_sibling`, `sum`, `english_terms`, `delta`, `untaught_difference`).
Обидва перераховано.

## Результат порівняння

| Файл | Розбіжностей > 1e-12 / структурних |
|---|---|
| `weights_control_7b.json` (E17/E17a) | **0** |
| `weights_base_7b.json` (who-pays, ваги 7B) | **0** |
| `nbsp_check.json` (22 набори мов) | **0** |
| `d2_beside.json` (усі 40 ключів: D2-підмножини, WMT24++ 8 пар, siblings 4b/9b/7b) | **0** |

## Числа

### `weights_control_7b.json` (E17/E17a; bielik-7b vs leolm-7b, 5 мов + eng, `wq_siblings`)
- `effect` = **0.843044 [0.787509, 0.899514]**; `largest untaught contrast` = **0.479506 [0.442733, 0.514888]**; `effect - largest contrast` = **0.363538 [0.305388, 0.422141]**; `untaught spread, SD` = **0.511945**.
- `dearer in Bielik`: pol **−1.186696**, deu **0.499393**, ukr **0.579506**, ces **−0.210621**, tur **−0.379507**.
- `DE net all` 0.502934, `without_ukr` 0.794457, `without_ces` 0.399394, `without_tur` 0.314951; `PL net all` 1.183155, `without_ukr` 0.891632, `without_ces` 1.286695, `without_tur` 1.371138; verdict_DE = verdict_PL = «узгоджується».

### `weights_base_7b.json` (who-pays ваги 7B проти Mistral-7B)
- `PL cheaper in Bielik vs base` **0.819168 [0.700304, 0.932515]**; `DE cheaper in LeoLM vs base` **0.427243 [0.301254, 0.549714]**; `mean cheaper` **0.623205 [0.511800, 0.728845]**.
- `PL dearer in LeoLM vs base` 0.367528; `DE dearer in Bielik vs base` 0.072150; `mean dearer` 0.219839; `share cheaper` **0.739232 [0.601519, 0.878248]**; `UK Bielik-base` 1.238118, `UK LeoLM-base` 0.658613; KL16 ratios: bielik/base pol 0.522369, deu 0.284836, ukr 1.238118, eng 1.0; leolm/base pol 0.595268, deu −0.214557, ukr 0.658613 (відтворено всі ключі JSON).

### `nbsp_check.json` (D-A6/D-A7 без Polish/Czech та без будь-яких двох мов)
- `all seven`: Q4_K_M проти кешу **0.791700 [0.550447, 0.934070]**; quantized weights проти кешу **0.862506 [0.654475, 0.971537]** (порядок моделей у `by_model`/`spearman` — як у закритому JSON: tinyllama, salamandra, gemma-2-2b-it, granite-3.3-2b, falcon3-3b, phi-4-mini).
- `without Polish and Czech`: Q4_K_M **0.762861 [0.452666, 0.934526]**; weights **0.846546 [0.580453, 0.976237]**.
- Усі 20 інших пар (`without two others: a, b`) — 0 розбіжностей; усі 22 набори × 2 метри.

### `d2_beside.json` (D2-підмножини + who-pays siblings)
- WMT24++ **8 пар** (усі 40 ключів у файлі; WMT blocks):
  - `wmt24pp | all`: did **0.516165 [0.283626, 0.789880]**, drop **0.356504 [0.157018, 0.602874]**, pairs 8, languages 4, verdict «підтверджено»;
  - `wmt24pp | without PLLuM` = те саме (PLLuM не в WMT);
  - `wmt24pp | bases that are not Gemma` (3 пари): did **0.793344 [0.288986, 1.262878]**, verdict «проміжний (3 пар, 2 мов): невизначено»;
  - `wmt24pp | Gemma bases` (5 пар): did **0.349857 [0.177965, 0.536218]**, verdict «проміжний (5 пар, 2 мов): підтверджено»;
  - решта `without <pair>` / `base family ...` — 0 розбіжностей.
- NTREX у закритому `d2_beside.json` — **9-парний знімок** (до додавання двох пар Llama-2 у `pairs.csv`; вони є в `d2_eleven.json`): `ntrex | all` did **0.553987 [0.323250, 0.805501]**, drop **0.323993**, pairs 9; `without PLLuM` 8 пар did 0.523051 [0.282344, 0.796342]; `bases that are not Gemma` 4 пари did 0.792313 [0.399591, 1.144988]; `Gemma bases` 5 пар did 0.363326 [0.167686, 0.550918]. Для звірки закритого файлу беремо цей 9-парний список; якщо запустити на 6b `pairs.csv` з 11 парами, NTREX-блоки зміняться на значення `d2_eleven.json` (11 пар: 0.525978), WMT лишиться 8 пар.
- Who-pays у `d2_beside.json` (обидва корпуси, 4B/9B/7B) — 0 розбіжностей; ключові:
  - NTREX: 4B own **1.256262**, lost **−1.003950**, sum 0.252312; 9B own **0.177761**, lost **0.337249**; 7B own **0.279708 [0.210811, 0.353854]**, lost **0.792003 [0.737763, 0.849700]**, sum 1.071711.
  - WMT24++: 4B own 1.106572, lost −0.854892; 9B own 0.190559, lost 0.296706; 7B own 0.364859 [0.321617, 0.407662], lost 0.700585 [0.635025, 0.768299].
  - Усі `delta` (base/adapted/sibling × 7 мов) та `untaught_difference` також 0 розбіжностей.

**Висновок:** усі чотири закриті JSON відтворено незалежним кодом із сирих CSV без розбіжностей.
