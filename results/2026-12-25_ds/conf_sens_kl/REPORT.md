# Поправка на впевненість виходу і KL у натах: дві таблиці з готових даних

2 січня 2027, гілка `agent2/2026-12-25-ds`. Джерело даних — архівні файли з комітів, без нових вимірювань: `claude/2026-12-22-bits @ 817032ca` (старі кеш/ваги, `wq_siblings`, `wq_da13`), `63f12980` (D-A20), `f3c836d6` (D-A21), `4c92d71e` (власне контрольоване навчання).

## Означення й відтворення

- Міра для ефекту «братів» у таблиці (а) — **перетин кривих `delta16`** (per-token KL на рівнях 8, 11, 16, 23, 32, 64; ціль — KL_англ(L=16); обрізання [−1, 2]), як у статті для всіх цих пар; рядок `measure` у CSV.
- Поправка: для кожної мови від `delta` віднято `0.5·log2((1−Σp²_X)/(1−Σp²_EN))`, де `Σp²` — середнє на токен нестисненої моделі: `sum(p2_sum)/sum(n)` по 32 вікнах; для старого кешу, де є лише `tokens_summary p2_mean`, поправка стала (позначено `p2_constant=true`). Для Llama-2-7B на NTREX `Σp²` узято з файлів ваг `wq_da13` (як у листі). Для Occiglot і Llama-2 на WMT24++ `p2_sum` знайдено в сирих кешевих файлах `support/data/<model>/<corpus>_<lang>.csv` (fp), тому кешеві клітинки там обчислені з поправкою по вікнах, а не позначені як «немає даних».
- Ефект «братів» — середнє двох навчених мов; 95 % інтервал — перцентильний бутстреп за 32 спільними вікнами, 10 000 вибірок, зерно 0 (`bits_da16.windows_draws`). Для власного навчання (UK-1/UK-2 проти BG-1/BG-2) ефект — середнє чотирьох перехресних контрастів, як у статті.
- Контроль (перетин кривих, кеш, NTREX, після поправки) виконано до таблиць: 4B **0.146627** [0.106989, 0.186422] → 0.147; 9B **0.374852** [0.320402, 0.426470] → 0.375; Mistral-7B **0.773286** [0.711709, 0.837947] → 0.773. Усі три збіглися з очікуваними округленими; див. `controls.json`.

- Таблиця (б): `kl_per_token_nats = Σ_w kl_w / Σ_w n_w`; `kl_per_100_en_tokens_nats = 100 · Σ_w kl_w / Σ_w n_eng,w`, де `n_eng,w` — кількість англійських токенів нестисненого тексту тієї самої моделі на тому самому корпусі. Рівні 16 (4 біти) і 8 (3 біти); кеш (`u16`,`u8`) і ваги (`w16`,`w8`, лише NTREX).

## Таблиця (а): ефект до й після поправки

Повні числа — `table_a_confidence_adjustment.csv`. Ефект — середнє двох навчених мов, 95 % інтервал у дужках.

| Пара | Домен | Корпус | До поправки | Після поправки | `p2` джерело | Примітка |
|---|---|---|---:|---:|---|---|
| 4b | cache | ntrex | +0.245 [+0.206, +0.285] | +0.147 [+0.107, +0.186] | tokens_summary p2_mean (constant per language/corpus) (стала) |  |
| 4b | cache | wmt24pp | +0.240 [+0.204, +0.276] | +0.160 [+0.123, +0.195] | tokens_summary p2_mean (constant per language/corpus) (стала) |  |
| 4b | weights | ntrex | +0.214 [+0.188, +0.239] | +0.115 [+0.092, +0.138] | wq_p2_sum (per window) |  |
| 9b | cache | ntrex | +0.496 [+0.442, +0.548] | +0.375 [+0.320, +0.426] | tokens_summary p2_mean (constant per language/corpus) (стала) |  |
| 9b | cache | wmt24pp | +0.490 [+0.430, +0.542] | +0.397 [+0.337, +0.450] | tokens_summary p2_mean (constant per language/corpus) (стала) |  |
| 9b | weights | ntrex | +0.427 [+0.394, +0.459] | +0.306 [+0.276, +0.335] | wq_p2_sum (per window) |  |
| mistral-leolm | cache | ntrex | +1.008 [+0.946, +1.072] | +0.773 [+0.712, +0.838] | tokens_summary p2_mean (constant per language/corpus) (стала) |  |
| mistral-leolm | cache | wmt24pp | +0.920 [+0.872, +0.970] | +0.710 [+0.662, +0.760] | tokens_summary p2_mean (constant per language/corpus) (стала) |  |
| mistral-leolm | weights | ntrex | +0.843 [+0.788, +0.900] | +0.609 [+0.561, +0.657] | wq_p2_sum (per window) |  |
| mistral-occiglot | cache | ntrex | +0.875 [+0.805, +0.955] | +0.684 [+0.617, +0.761] | raw_cache_fp_p2_sum (per window); tokens_summary p2_mean (constant per language/corpus) | Occiglot cache Σp² from raw cache fp files (no tokens_summary) |
| mistral-occiglot | cache | wmt24pp | +0.760 [+0.703, +0.821] | +0.589 [+0.531, +0.652] | raw_cache_fp_p2_sum (per window); tokens_summary p2_mean (constant per language/corpus) | Occiglot cache Σp² from raw cache fp files (no tokens_summary) |
| mistral-occiglot | weights | ntrex | **немає даних** | **немає даних** | немає даних | немає даних: ваги для цієї пари відсутні |
| llama2 | cache | ntrex | +0.352 [+0.302, +0.408] | +0.222 [+0.173, +0.277] | weight_files_wq_da13_p2_sum (per window) | Σp² per window from weight files wq_da13 (as instructed) |
| llama2 | cache | wmt24pp | +0.317 [+0.275, +0.361] | +0.198 [+0.155, +0.240] | raw_cache_fp_p2_sum (per window) |  |
| llama2 | weights | ntrex | +0.300 [+0.269, +0.328] | +0.170 [+0.141, +0.196] | wq_p2_sum (per window) |  |
| da20 | cache | ntrex | +0.641 [+0.561, +0.708] | +0.556 [+0.480, +0.619] | windows.csv p2_sum (per window) | Krikri has a different tokenizer: per-token Σp² not directly comparable |
| da20 | cache | wmt24pp | +0.533 [+0.448, +0.592] | +0.486 [+0.403, +0.544] | windows.csv p2_sum (per window) | Krikri has a different tokenizer: per-token Σp² not directly comparable |
| da20 | weights | ntrex | **немає даних** | **немає даних** | немає даних | немає даних: ваги для цієї пари не міряли |
| da21 | cache | ntrex | +0.634 [+0.553, +0.724] | +0.493 [+0.415, +0.580] | windows.csv p2_sum (per window) |  |
| da21 | cache | wmt24pp | +0.695 [+0.612, +0.779] | +0.566 [+0.483, +0.649] | windows.csv p2_sum (per window) |  |
| da21 | weights | ntrex | **немає даних** | **немає даних** | немає даних | немає даних: ваги для цієї пари не міряли |
| da16 | cache | ntrex | +0.455 [+0.417, +0.494] | +0.281 [+0.247, +0.316] | windows.csv p2_sum (per window) | effect E = mean of two taught languages over 4 UK/BG contrasts |
| da16 | cache | wmt24pp | +0.479 [+0.451, +0.508] | +0.320 [+0.296, +0.345] | windows.csv p2_sum (per window) | effect E = mean of two taught languages over 4 UK/BG contrasts |
| da16 | weights | ntrex | +0.353 [+0.330, +0.377] | +0.178 [+0.158, +0.200] | windows.csv p2_sum (per window) | effect E = mean of two taught languages over 4 UK/BG contrasts |

**Результат проти тези:** після поправки жоден ефект не стає нульовим чи від'ємним: усі 21 обчислені клітинки таблиці (а) мають додатний точковий ефект і 95 % інтервал цілком вище нуля. Поправка зменшує всі ефекти (наприклад, 4B кеш NTREX 0.245→0.147, ваги 0.214→0.115; власне навчання ваги 0.353→0.178), але не перевертає знак у жодній парі.

## Таблиця (б): KL у натах

`table_b_kl_nats.csv` — 468 рядків (пара × домен × корпус × рівень × модель × мова). Пропуски позначено `немає даних` (54 рядки): ваги D-A20 і D-A21 не міряли (по 18 рядків), ваги 4B і Llama-2 без базової моделі (по 6), ваги Occiglot без моделі Occiglot (6); решта — заповнені. Для Krikri (інший токенізатор) у полі `note` стоїть `Krikri tokenizer differs`; для власного навчання окремі рядки для base, UK-1, UK-2, BG-1, BG-2.

## Відтворення

```bash
python results/2026-12-25_ds/conf_sens_kl/analyze_conf_sens_kl.py
```
