# Незалежний перерахунок D-A7 (`gguf.json` / `tab_text_cost`) і sibling-пар (`cache_siblings`, `weights_siblings`)

Джерело: `origin/claude/2026-12-22-bits` @ `6b384dbf` (сирі CSV: `results/2026-12-22_support/gguf/*.cuda/ntrexgguf_*.csv`, `results/2026-12-22_support/iso/*/ntrexiso_*.csv`, `results/2026-12-22_support/data/*/windows.csv`, `results/2026-12-22_bits/data/*/windows.csv`, `results/2026-12-22_support/wq_siblings/*/ntrexwq_*.csv`; `ids_meta.json` chars; для r-колонки таблиці — `paper@c21cf8e3:paper/latex/generated/tab_text_cost.tex`).
Скрипт: `recount_da7_siblings.py` (читає лише `git show`; **не імпортує** `bits_support.py`/`bits_analyze.py`; власні `b_at`, `delta16`, `corr/order/levels`, `cluster_boot/regress/d6`, `equal_noise`, bootstrap `ci`).
Запуск: `systemd-run --user --scope -q -p MemoryMax=4G python3 results/2026-12-25_ds/da7_and_siblings/recount_da7_siblings.py` → `recount_result.json`.

## Результат порівняння

| Закритий JSON | Розбіжностей > 1e-12 / структурних |
|---|---|
| `gguf.json` | **0** |
| `cache_siblings.json` | **0** |
| `weights_siblings.json` (4B) | **0** |
| `weights_siblings_9b.json` | **0** |
| `weights_siblings_7b.json` (спільні поля/ключі) | **0** |
| `tab_text_cost.tex` колонка `r` (моделі + All six) | **0** (усі 7 значень збігаються) |

## D-A7 / `gguf.json` (6 моделей: falcon3-3b, gemma-2-2b-it, granite-3.3-2b, phi-4-mini, salamandra-2b, tinyllama-1.1b; NTREX)

- Вердикт `підтверджено`; `Q4_K_M` порядок мов r = **0.791700 [0.550447, 0.934070]**; по моделях: 0.981872, 0.877628, 0.876831, 0.822382, 0.942856, 0.248631; Spearman >0 у 6/6 (0.9286, 0.6786, 0.7500, 0.8571, 0.8929, 0.0714).
- Усі формати (r проти кешу): Q8_0 **0.428236 [0.160350, 0.711373]**, Q6_K **0.491361 [0.285752, 0.710572]**, Q5_K_M **0.695193 [0.441631, 0.895434]**, Q4_K_M **0.791700 [0.550447, 0.934070]**, Q3_K_M **0.851517 [0.633087, 0.962937]**, Q2_K **0.707095 [0.351967, 0.958644]**.
- `r_without_language_means` = **0.817731**; `r_different_windows` = **0.768715**.
- `levels`: format **0.271565 [0.161225, 0.382902]**, cache_half_log **0.294835 [0.128776, 0.456820]**; `bits_per_weight` order **0.764662 [0.520206, 0.926297]**, level 0.267016.
- Наклон NLL (D6 для Q4_K_M): **0.930676 [0.802427, 1.140965]**, tokens −0.571854 [−0.817063, −0.382516]; без родини всі 6 значень 0.86–1.00; `with_language` nll 0.861873 [0.598575, 1.121055]; `undefined_draws=0`; вердикт підтверджено.
- `against_equal_noise`: r_noise_cache 0.402243 [−0.012661, 0.756814]; r_format_noise 0.746990 [0.637134, 0.853934]; r_format_minus_r_noise **0.389457 [0.166139, 0.619541]**.
- `tab_text_cost.tex`, колонка `r`: Falcon3-3B 0.98, Gemma-2-2B-IT 0.88, Granite-3.3-2B 0.88, Phi-4-mini 0.82, Salamandra-2B 0.94, TinyLlama-1.1B 0.25, All six 0.79 — усі збігаються з перерахунком (0.9819, 0.8776, 0.8768, 0.8224, 0.9429, 0.2486, mean 0.7917). Нижня/верхня межі `95% lower/upper` r у таблиці — власний бутстреп seed paper (`numbers_short.md`), не з `gguf.json` (не порівнювалися як розбіжність).
- `tied` і `device` також відтворено; усі 6 `gates.pass=True` перевірено перед обчисленням.

## `cache_siblings.json` (E1–E3, E13 cache; сирі windows.csv, 4B/9B/7B)

| Пара | Корпус | mean [95% CI] | PL/UK, DE/BG | вердикт |
|---|---|---|---|---|
| 4B (MamayLM-4B / BgGPT-4B) | NTREX | **0.245376 [0.206430, 0.285348]** | UK 0.261519, BG 0.229233 | повторено |
| 4B | WMT24++ | **0.240213 [0.204774, 0.275612]** | UK 0.246042, BG 0.234384 | повторено |
| 9B (MamayLM-9B / BgGPT-9B) | NTREX | **0.496049 [0.441878, 0.549771]** | UK 0.542282, BG 0.449815 | повторено |
| 9B | WMT24++ | **0.489629 [0.430516, 0.542969]** | UK 0.392916, BG 0.586342 | повторено |
| 7B (Bielik-7B / LeoLM-7B) | NTREX | **1.007758 [0.945743, 1.072861]** | PL 1.356845, DE 0.658671 | повторено |
| 7B | WMT24++ | **0.919793 [0.869932, 0.969156]** | PL 1.354548, DE 0.485038 | повторено |

## `weights_siblings*.json` (E10–E11, E13? weights, E16; сирі `wq_siblings`)

| Пара | mean [95% CI] | навчені мови | вердикт |
|---|---|---|---|
| 4B (MamayLM-4B / BgGPT-4B) | **0.214081 [0.188365, 0.239431]** | UK 0.248611, BG 0.179551 | повторено |
| 9B (MamayLM-9B / BgGPT-9B) | **0.426809 [0.394317, 0.460224]** | UK 0.430427, BG 0.423191 | повторено |
| 7B (Bielik-7B / LeoLM-7B) | **0.843044 [0.786825, 0.900697]** | PL 1.186696, DE 0.499393 | повторено |

- `weights_siblings.json` (4B): усі 7 `deltas` моделей і вердикт — 0 розбіжностей; `weights_siblings_9b.json`: усі 3 мови (pol/bul/ukr) × 2 моделі — 0 розбіжностей.
- `weights_siblings_7b.json`: спільні поля (pol/deu/mean/verdict і `deltas` deu/pol/ukr для обох моделей) — 0 розбіжностей. На `6b384dbf` у `wq_siblings` для Bielik/LeoLM уже є файли `ces` і `tur` (додані пізніше для контролю E17), яких немає в закритому `weights_siblings_7b.json`; наш перерахунок дає для них `bielik.ces=0.393209`, `leolm.ces=0.603830` (різниця −0.2106), `bielik.tur=0.224277`, `leolm.tur=0.603784` (різниця −0.3795), що збігається з `weights_control_7b.json` (`dearer in Bielik ces/tur` = −0.2106/−0.3795). Тому для відтворення саме закритих sibling-чисел 7B достатньо deu/pol/ukr; додаткові мови не змінюють жодного закритого числа.

**Висновок:** усі закриті числа D-A7 (`gguf.json`, `tab_text_cost` r) і sibling-вердиктів E1–E3/E10–E11/E13/E16 відтворено незалежним кодом із сирих CSV без розбіжностей.
