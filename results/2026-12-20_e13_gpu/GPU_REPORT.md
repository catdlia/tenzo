# E13-GPU — звіт сесії (набори G і S, Kaggle T4)

## Що готово / що далі (коротко)

- Гілка `agent2/2026-12-20-e13` опублікована; план координатора (`origin/claude/2026-12-20-e13@8842de2`, sha256 `3f8aea8b…`) не дублюється (`results/2026-12-20_e13/PLAN_REF.md`); поправки до даних S-A1 і S-A2 — у `results/2026-12-20_e13/SURVEY_AMENDMENT.md` (S-A2: виміряно 1.0754 GPU-год на m1, оцінка 20–27 GPU-год).
- Збірка `catdlia/tenzo-e13-build` (CUDA sm_75, усі 16 пар FA) — **0.5559 GPU-год**; V2-lite HF-еталони для всіх 6 моделей G (CPU, 0 GPU-год) зібрані.
- **Перше ядро m1 завершено** (`catdlia/tenzo-survey-e13-m1`, Qwen2.5-1.5B, G_main 8 мов × 31 конфігурація): 3871.6 с = **1.0754 GPU-год**; усі гейти (V1 16/16, V2-lite, rot on/off, `f16/f16` on=off, A3.1 n_ctx, 16/16 KV-пар) пройдено; 248 рядків.
- **Друге ядро m2 завершено** (`catdlia/tenzo-survey-e13-m2`, Qwen3-1.7B-Base + Llama-3.2-3B паралельно на 2×T4): 6146.3 с = **1.7073 GPU-год**; обидві моделі пройшли V1 16/16 і V2-lite, усі rot/FA/CUDA/splits/`f16/f16` on=off гейти; +496 рядків.
- **Третє ядро m3 частково** (`catdlia/tenzo-survey-e13-m3`, Gemma-3-4B-PT + EuroLLM-1.7B): 4836.2 с = **1.3434 GPU-год**; Gemma-3-4B-PT повністю пройшла гейти й додала 248 рядків; EuroLLM-1.7B впав до даних, бо до job-спеки m3 не був прикріплений приватний датасет `catdlia/tenzo-e13-eurollm` (виправлено в генераторі).
- **Четверте ядро m4 завершено** (`catdlia/tenzo-survey-e13-m4`, EuroLLM-1.7B + Llama-3.1-8B на 2×T4): 5856.4 с = **1.6268 GPU-год**; обидві моделі пройшли V1 16/16 і V2-lite, усі rot/FA/CUDA/splits/`f16/f16` on=off гейти; **G_main повний 6/6, таблиця 1488 рядків**.
- Попередні два запуски m1 впали до даних (баги шаблону, не rel-дані): ≈0.0606 GPU-год; разом зі збіркою, m1–m4 витрачено **6.3694 GPU-год** із бюджету E13 ≤ 60.
- **S1-V (NTREX) повний: 6/6 моделей G, 160 рядків.** `s1v-1` (Qwen2.5-1.5B + Qwen3-1.7B-Base, 0.3067 GPU-год), `s1v-2` (Llama-3.2-3B + Gemma-3-4B-PT, 0.3896 GPU-год) і `s1v-3` (EuroLLM-1.7B + Llama-3.1-8B, 1313.2 с = **0.3648 GPU-год**): усі V1 8/8 мов pass, усі сирі лог-гейти/`f16/f16` on=off/детермінізм/GGUF identity pass; `s1v/table_e13_s1v.csv` — 160 рядків (20 конфігів A4 × 8 мов). Вердикти S1-V рахує координатор.
- S1-V підготовка: ids/meta (40 файлів) і список конфігів A4 закомічені E13 у `origin/claude/2026-12-20-e13@54e536c`; копія `results/2026-12-20_e13/s1v/`, сирий NTREX-датасет `catdlia/tenzo-e13-ntrex` (поза git), шаблон `notebooks/kaggle_e13_s1v_run.py`, job-спеки `survey_e13_s1v_1..3.json`, `scripts/e13_ingest.py --subdir s1v` і `scripts/e13_s1v_table.py`. S1-V іде **до** набору S × EN+UK за A3.5/A4.
- **Набір S, EN+UK × сітка C — 1/3 ядер:** `catdlia/tenzo-survey-e13-s-enuk-1` (Qwen3-0.6B-Base + Llama-3.2-1B на 2×T4): 627.3 с = **0.1742 GPU-год**; обидві моделі V1 16/16 pass, V2-lite `pass`, усі rot/FA/CUDA/splits/`f16/f16` on=off гейти (6 пар сітки C); +44 рядки (по 22 на модель), таблиця **1532 рядки, 8 моделей**; `kv_bytes_check.csv` 481 блок, 481/481 match, 16 типів (K,V) покрито, нові моделі 6/6 пар сітки C.
- **Набір S, EN+UK × сітка C — 2/3 ядер:** `catdlia/tenzo-survey-e13-s-enuk-2` (Qwen3-4B-Base + SmolLM2-1.7B на 2×T4): 806.2 с = **0.2239 GPU-год**; обидві моделі V1 16/16 pass, V2-lite `pass`, усі rot/FA/CUDA/splits/`f16/f16` on=off гейти (6 пар сітки C); +44 рядки, таблиця **1576 рядків, 10 моделей**; `kv_bytes_check.csv` 533 блоки, 533/533 match, 16 типів (K,V). Третє ядро `s_enuk_3` (Gemma-3-1B-PT + OLMo-2-0425-1B) запущено.
- **Набір S, EN+UK × сітка C — `s_enuk_3` частково:** `catdlia/tenzo-survey-e13-s-enuk-3` (Gemma-3-1B-PT + OLMo-2-0425-1B): 536.5 с = **0.1490 GPU-год**; **OLMo-2-0425-1B** COMPLETE усі гейти pass (+22 рядки; таблиця **1598 рядків, 11 моделей**; `kv_bytes_check.csv` 559 блоків, 559/559 match, 16 типів (K,V)); **Gemma-3-1B-PT** впала до даних у `convert_hf_to_gguf.py`: у дзеркалі `unsloth/gemma-3-1b-pt` лежить застарілий `model.safetensors.index.json` на 2 шарди, а фактичний файл — один `model.safetensors` (sha256 `ee5250f6…`); виправлено `ignore_patterns` у job-генераторі, retry-ядро `s_enuk_3b` (лише Gemma-3-1B-PT) завершено нижче.
- **Набір S, EN+UK × сітка C — повний 6/6 моделей, 1620 рядків.** Retry `catdlia/tenzo-survey-e13-s-enuk-3b` (Gemma-3-1B-PT, `ignore_patterns` проти застарілого індексу): 527.1 с = **0.1464 GPU-год**; V1 16/16 pass, V2-lite `pass` (EN PPL 20.0971, UK 12.7733; HF legacy32 EN 1.000127, UK 1.000246; GGUF sha `2d28bf6c…`), усі rot/FA/CUDA/splits/`f16/f16` on=off/детермінізм гейти, KV 6/6 пар сітки C; +22 рядки. `table_e13_survey.csv` — **1620 рядків, 12 моделей** (6 G × 248 + 6 S × 22), усі `v2lite=pass`; `kv_bytes_check.csv` 585 блоків, 585/585 match, 16 типів (K,V).
- **Розширені мови × сітка C на наборі G — 1/3 ядер:** `catdlia/tenzo-survey-e13-ext-g-1` (Qwen2.5-1.5B + Qwen3-1.7B-Base на 2×T4, 7 розширених мов `fra,kaz,fin,kat,arb,hin,zho` × 11 конфігурацій): 2765.5 с = **0.7682 GPU-год**; обидві моделі V1 16/16 pass, V2-lite `pass` (FLORES-гейт), усі rot/FA/CUDA/splits/`f16/f16` on=off гейти на 4 кошиках `n_ctx` (512/768/1024/1280), KV 6/6 пар сітки C; +154 рядки (77 на модель), таблиця **1774 рядки, 12 моделей**; `kv_bytes_check.csv` 681 блок, 681/681 match, 16 типів (K,V). Друге ядро `ext_g_2` (Llama-3.2-3B + Gemma-3-4B-PT) запущено.
- **Розширені мови × сітка C на наборі G — 2/3 ядер:** `catdlia/tenzo-survey-e13-ext-g-2` (Llama-3.2-3B + Gemma-3-4B-PT, C_ext7) 3059.2 с = **0.8498 GPU-год**; обидві моделі V1 16/16, V2-lite `pass`, усі rot/FA/CUDA/splits/`f16/f16` on=off гейти (Llama 3 кошики 512/768/2304; Gemma 1 кошик 512), KV 6/6 пар сітки C; +154 рядки, таблиця **1928 рядків, 12 моделей**; `kv_bytes_check.csv` 729 блоків, 729/729 match, 16 типів (K,V).
- **СТАТУС: GPU-роботи E13 призупинено через тижневу квоту спільного акаунта** (`kaggle quota` 22:18 EET: використано 44.97 год / 45.00, лишилось **0.03 год**; оновлення 26.12 00:00 UTC). Витрачено E13 **9.7420 GPU-год** із бюджету ≤60 (A3.4) — бюджет не вичерпано, обмеження саме акаунта. Залишились невиконаними: `ext_g_3` (EuroLLM-1.7B + Llama-3.1-8B), `s_rest_1..3` (решта основних мов S), `jpn_1..3` (японська); жодних вердиктів S1–S4 не раховано. Зовнішній done/gpu-маркер навмисно не торкали: блоки лишились, це пауза до оновлення квоти, не стоп за правилом.
- Вердикти S1–S4 не рахуються (це координатор); у звіті лише гейти, витрати й описові порівняння.

## Витрати GPU (оновлюється після кожного ядра)

| Ядро | Дата (EET) | Секунди | GPU-год | Разом | Примітка |
|---|---:|---:|---:|---:|---|
| `tenzo-e13-build` | 21.12 | 2001.3 | 0.5559 | 0.5559 | CUDA, 16 пар FA |
| `tenzo-survey-e13-hfref-m1_g6` | 21.12 | 718.4 | 0.0000 | 0.5559 | CPU, 5/6 HF-еталонів |
| `tenzo-survey-e13-hfref-eurollm` | 21.12 | 141.5 | 0.0000 | 0.5559 | CPU, EuroLLM-1.7B |
| `tenzo-survey-e13-m1` (спроба 1) | 21.12 | 13.8 | 0.0038 | 0.5597 | помилка шаблону до даних |
| `tenzo-survey-e13-m1` (спроба 2) | 21.12 | 204.3 | 0.0568 | 0.6165 | помилка лог-гейта до сітки |
| `tenzo-survey-e13-m1` | 22.12 | 3871.6 | 1.0754 | 1.6919 | Qwen2.5-1.5B, G_main, 248 рядків |
| `tenzo-survey-e13-m2` | 22.12 | 6146.3 | 1.7073 | 3.3992 | Qwen3-1.7B + Llama-3.2-3B, G_main, 2×T4 parallel, +496 рядків |
| `tenzo-survey-e13-m3` | 22.12 | 4836.2 | 1.3434 | 4.7426 | Gemma-3-4B-PT G_main (+248 рядків); EuroLLM-1.7B не мав датасету (виправлено) |
| `tenzo-survey-e13-m4` | 22.12 | 5856.4 | 1.6268 | 6.3694 | EuroLLM-1.7B + Llama-3.1-8B, G_main, 2×T4 parallel, +496 рядків; G 6/6 |
| `tenzo-survey-e13-s1v-1` | 22.12 | 1104.1 | 0.3067 | 6.6761 | S1-V NTREX, Qwen2.5-1.5B + Qwen3-1.7B-Base, 2×T4 parallel, +56 рядків; усі гейти pass |
| `tenzo-survey-e13-s1v-2` | 22.12 | 1402.5 | 0.3896 | 7.0657 | S1-V NTREX, Llama-3.2-3B + Gemma-3-4B-PT, 2×T4 parallel, +56 рядків; усі гейти pass |
| `tenzo-survey-e13-s1v-3` | 22.12 | 1313.2 | 0.3648 | 7.4305 | S1-V NTREX, EuroLLM-1.7B + Llama-3.1-8B, 2×T4 parallel, +48 рядків; S1-V повний 6/6, 160 рядків |
| `tenzo-survey-e13-s-enuk-1` | 22.12 | 627.3 | 0.1742 | 7.6047 | set-S EN+UK × C, Qwen3-0.6B-Base + Llama-3.2-1B, 2×T4 parallel, +44 рядки; усі гейти pass |
| `tenzo-survey-e13-s-enuk-2` | 22.12 | 806.2 | 0.2239 | 7.8286 | set-S EN+UK × C, Qwen3-4B-Base + SmolLM2-1.7B, 2×T4 parallel, +44 рядки; усі гейти pass |
| `tenzo-survey-e13-s-enuk-3` | 22.12 | 536.5 | 0.1490 | 7.9776 | set-S EN+UK × C: OLMo-2-0425-1B complete (+22 рядки); Gemma-3-1B-PT failed before data (stale index in mirror; fixed, retry s_enuk_3b) |
| `tenzo-survey-e13-s-enuk-3b` | 22.12 | 527.1 | 0.1464 | 8.1240 | set-S EN+UK × C retry, Gemma-3-1B-PT, +22 рядки; S EN+UK повний 6/6, 1620 рядків, 12 моделей |
| `tenzo-survey-e13-ext-g-1` | 22.12 | 2765.5 | 0.7682 | 8.8922 | set-G extended 7 langs × C, Qwen2.5-1.5B + Qwen3-1.7B-Base, 2×T4 parallel, +154 рядки; усі гейти pass |
| `tenzo-survey-e13-ext-g-2` | 22.12 | 3059.2 | 0.8498 | 9.7420 | set-G extended 7 langs × C, Llama-3.2-3B + Gemma-3-4B-PT, 2×T4 parallel, +154 рядки; усі гейти pass |

Тижнева квота акаунта (45 год, оновлення 26.12 00:00 UTC): за `kaggle quota` на 22:18 EET використано 44.97 год, лишилось **0.03 год** (спільний акаунт із іншими сесіями; це обмеження розкладу, не дефіцит бюджету E13). Бюджет E13 ≤ 60 GPU-год (A3.4): витрачено **9.7420 GPU-год**; оцінка решти — у S-A2 (разом ≈20–27 GPU-год).

## 1. Реєстр, ids, amendment

- ids/ids_meta/`e13_registry.py`/`e13_make_ids.py` — дослівні копії `origin/claude/2026-12-20-e13@d153fad` (усі 128 файлів ids перевірено за хешами; EN/UK контролі T53/survey/realkv).
- `results/2026-12-20_e13/survey_models.json` — репозиторії, `hf_revision`, sha256 шардів, BOS, `vocab_rows`, архітектура, PPL-межі для 12 моделей; gated-дзеркала `unsloth/*` звірено з офіційними репо за LFS sha256.
- EuroLLM-1.7B (gated) — приватний Kaggle dataset `catdlia/tenzo-e13-eurollm` з локальної копії T53; у Kaggle монтується як `/kaggle/input/datasets/catdlia/tenzo-e13-eurollm` (шаблон має fallback), sha256 усіх 7 файлів перевіряється в ядрі.
- Сирий текст вікон — приватний Kaggle dataset `catdlia/tenzo-e13-texts` (`e13_flores16_texts.json`), архів FLORES `b8b0b767…`; у git лише ids/хеші.

## 2. Гейти (записані до даних)

- V1: `ids_file_equals_hf_encode=32/32`, `detok_raw` = HF decode (±1 провідний пробіл), `n_vocab=vocab_rows`; заувага про Qwen `arb`/`hin`: `hf_decode_exact` 29/32 і 18/32 через Unicode-нормалізацію в `ids_meta.json`, за правилом «як у T53/survey» це не провал V1 (деталі в S-A1); на m1 `detok_raw_exact=32/32` для обох.
- V2-lite: PPL-межі, детермінізм `f16/f16` на вікнах 0–1, `fa=1`, KV на CUDA, сталий `graph_splits`, rot-гейт у сирому лозі, повне покриття 16 (G) / 6 (C) пар KV-буферів, GGUF audit+sha256, HF-еталон на 2 вікнах (ratio ∈ [0.99,1.01]).
- rot-off: у сирому лозі кожного виклику `attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)`, `n_rot_k = n_rot_v = 0`; rot-on: iff-матриця за типами K/V; `f16/f16` on = off: off-виклик містить `f16/f16`, `w`/`lp` побайтово рівні для всіх мов кошика; журнали не обрізаються за кількістю рядків (лише фільтр per-layer шуму; хеш і кількість рядків сирого логу в `kernel_meta`).
- A3.1 `n_ctx`: кожна пара (модель, мова) має header `n_ctx` = A1; на m1 `nctx_check` EN при 256 і 1280: pooled ratio 1.0, max |ΔNLL| 0.0.

## 3. m1 — Qwen2.5-1.5B, G_main (8 мов × сітка G)

- **Гейти:** V1 16/16 мов pass (усі `ids=HF encode`, `detok_raw_exact=32/32`; `arb` 29/32 і `hin` 18/32 лише щодо сирого тексту); V2-lite `pass`: EN PPL 18.9485, UK 9.1363; детермінізм ratio 1.0, max|ΔNLL| 0.0; `f16/f16` on=off побайтово для всіх 8 мов; rot-off 3 кошики × (force disabled, `n_rot_k=n_rot_v=0`); rot-on 3 кошики × 15 пар (iff-матриця); `graph_splits=2` усюди; `fa=1`, `kvdev=CUDA0`; GGUF Q8_0 sha256 `a34f8c1a…`, 338 тензорів `{F32:141, Q8_0:197}`; HF-еталон engine/HF EN 0.999333, UK 1.000730.
- **KV bytes:** 99 блоків у 12 логах (усі 16 пар × 3 `n_ctx` 256/512/1280), усі 99 match=True до формули (допуск 0.011·4 MiB = 0.044 MiB); файл `kv_bytes_check.csv`.
- **Таблиця:** `table_e13_survey.csv`, 248 рядків (8 мов × 31 конфігурація), колонки розділу 6 + `n_ctx`, `nll_base`/`nll` — пулові суми, `rot=na` лише один рядок `f16/f16` на мову; `source=e13_survey`, `v1=pass`, `v2lite=pass`.
- **Описово (не вердикт):** `q4_0/q4_0` on: EN rel +139.245%, UK +178.784% (R_UK = +39.540 п.п., CI [29.350, 49.204]); off: EN +165.133%, UK +174.845% (R_UK = +9.712 п.п., CI [0.062, 18.733]).
- **Порівняння з наявним T53 CPU Q8_0 (n_ctx 512), не змішуючи в таблиці:** `f16/f16` T4/CPU EN 0.999797 (−0.020%), UK 0.999825 (−0.017%); `q4_0/q4_0` on T4/CPU EN 1.001045 (+0.104%), UK 1.000735 (+0.074%); тобто різниця пристрою ~0.02–0.1% на пуловому NLL і ~0.25–0.3 п.п. на rel, узгоджується з допуском різних пристроїв; рядки T4 і CPU не змішуються.

## 3б. m2 — Qwen3-1.7B-Base + Llama-3.2-3B, G_main (2×T4 паралельно)

- **Гейти:** обидві моделі `Qwen3-1.7B-Base` і `Llama-3.2-3B` — V1 16/16 pass (Qwen3 `arb` 29/32, `hin` 18/32 лише щодо сирого тексту; `detok_raw_exact=32/32`), V2-lite `pass`:
  - Qwen3-1.7B: EN PPL 19.7712, UK 5.9737; HF-еталон legacy32 engine/HF EN 1.000309, UK 1.003966; GGUF sha256 `b219eb26…`, audit `a708019d…`.
  - Llama-3.2-3B: EN PPL 16.2651, UK 10.9779; HF-еталон legacy32 EN 0.998693, UK 0.998811; GGUF sha256 `86a7d9e0…`, audit `c0aaeac4…`; дзеркало `unsloth/Llama-3.2-3B` перевірено за 2/2 LFS sha256 офіційного repo.
- Детермінізм 1.0 / max|ΔNLL| 0.0; `f16/f16` on=off побайтово для всіх мов (Qwen3: 256/512/1280; Llama-3.2-3B: 256/512); rot on/off calls: 1/15/16 блоків на кошик, `problems=[]`; `graph_splits=2` скрізь; `fa=1`, `kvdev=CUDA0`; KV-буфери 16/16 пар.
- **Таблиця:** після m2 — **744 рядки** (3 моделі: qwen2.5-1.5b, qwen3-1.7b-base, llama-3.2-3b × 248), `kv_bytes_check.csv`: 263 блоки, 263/263 match, 16 пар, 3 моделі.
- **Описово:** рядки додані в `table_e13_survey.csv`; жодних вердиктів не раховано.

## 3в. m3 — Gemma-3-4B-PT, G_main (EuroLLM-1.7B упав до даних)

- **Gemma-3-4B-PT:** V1 16/16 pass (`detok_raw_exact=32/32` для всіх мов); V2-lite `pass`: EN PPL 15.8765, UK 9.0908; HF-еталон legacy32 engine/HF EN 1.000287, UK 1.000575; GGUF Q8_0 sha256 `b5a067ab…`, audit `168c38c9…` (444 тензори `{F32:205, Q8_0:239}`); дзеркало `unsloth/gemma-3-4b-pt` перевірено за 2/2 LFS sha256 (`8f5b423a…`, `d3d22b1a…`); детермінізм 1.0/0.0; `f16/f16` on=off побайтово для всіх мов; rot on/off 1/15/16 блоків, `graph_splits=2`, `fa=1`, `kvdev=CUDA0`, KV-буфери 16/16.
- **EuroLLM-1.7B:** помилка до даних — приватний датасет `catdlia/tenzo-e13-eurollm` не був прикріплений до job-спеки m3 (генератор виправлено; m4 має обидва датасети). Рядків EuroLLM немає.
- Таблиця після m3: **992 рядки** (4 моделі × 248); `kv_bytes_check.csv`: 329 блоків, 329/329 match, 16 пар, 4 моделі.

## 3г. m4 — EuroLLM-1.7B + Llama-3.1-8B, G_main (2×T4 паралельно; G_main 6/6)

- **EuroLLM-1.7B:** V1 16/16 pass (SPM: `detok_raw_exact=0`, `detok_raw_equal_after_one_leading_space=32/32`, `ids_file_equals_hf_encode=32/32` — прийнято survey A1); V2-lite `pass`: EN PPL 17.0778, UK 11.4402; HF-еталон legacy32 engine/HF EN 1.002181, UK 1.001028; GGUF Q8_0 sha256 `788aa0c0…`, audit `15fc8318…`; локальна копія T53: 7/7 файлів sha256 перевірено (`pytorch_model.bin bfe9be53…`), джерело — приватний датасет; детермінізм 1.0/0.0; `f16/f16` on=off побайтово (n_ctx 512); rot on/off 1/15/16 блоків, `problems=[]`, `graph_splits=2`, `fa=1`, `kvdev=CUDA0`, KV 16/16.
- **Llama-3.1-8B:** V1 16/16 pass (`detok_raw_exact=32/32`); V2-lite `pass`: EN PPL 14.2890, UK 9.0082; HF-еталон legacy32 EN 1.001860, UK 1.000578; GGUF Q8_0 sha256 `b9f97f8c01a4…` (збігається з survey meta), audit `29db5204…`; дзеркало `unsloth/Meta-Llama-3.1-8B` 4/4 LFS sha256; детермінізм 1.0/0.0; `f16/f16` on=off побайтово (n_ctx 256/512); rot blocks 1/15/16, `graph_splits=2`, `fa=1`, KV 16/16.
- **Таблиця:** **1488 рядків (6 моделей × 248)** — G_main повний 6/6, усі `v2lite=pass`; `kv_bytes_check.csv`: 429 блоків, 429/429 match, 16 пар, 6 моделей.

## 3д. S1-V — вимірювальний блок NTREX (без вердиктів)

- Джерело ids/конфігів: `origin/claude/2026-12-20-e13@54e536c`; скопійовано `results/2026-12-20_e13/s1v/` (40 ids + `meta.json` + `configs.json`, 2.8 МБ, жодного файлу >5 МБ); PLAN не дублюється.
- Сирий NTREX-текст (`ntrex_s1v_texts.json`, 354 КБ) — приватний Kaggle dataset `catdlia/tenzo-e13-ntrex`; у git лише ids/хеші.
- Шаблон `notebooks/kaggle_e13_s1v_run.py`: конвертація GGUF Q8_0, V1 на NTREX ids/текстах (8 основних мов), потім для кожного кошика `n_ctx` — `f16/f16` (`rot=na`), усі `rot=on` конфіги моделі зі списку A4, off-виклик із rot-off конфігами моделі + `f16/f16`; сирі лог-гейти ті самі (FA, CUDA KV, сталий `graph_splits`, rot off = force disabled + `n_rot_k=n_rot_v=0`, rot on iff-матриця), перевірка `f16/f16` on=off побайтово і детермінізму на вікнах 0–1.
- Інгіст — окремо в `results/2026-12-20_e13_gpu/s1v/` (`e13_ingest.py --subdir s1v`), бо імена файлів балів збігаються з FLORES; `scripts/e13_s1v_table.py` пише `s1v/table_e13_s1v.csv` у колонках розділу 6 + `n_ctx` (`source=e13_s1v`, `device=cuda: CUDA0`, `v2lite` = модельний статус FLORES згідно з замороженими `verdict_rule_notes@54e536c`, із перевіркою однаковості GGUF sha256/тензорного підпису з FLORES-фазою за A3.2) і перевіряє точний список конфігів, header-и, логи, `f16/f16` on=off і детермінізм. `analyze_e13.py --ntrex-csv` приймає цей CSV окремо від FLORES. Політика V1: збій V1 у будь-якій з 8 основних мов закриває гейт цієї моделі повністю (консервативно, fail-closed; план §3 — по-парний, тож часткову модель можна пізніше відкрити, якщо перейти на рядки за мовами).
- **s1v_1 COMPLETE** (`catdlia/tenzo-survey-e13-s1v-1`): 1104.1 с = 0.3067 GPU-год; qwen2.5-1.5b (4 конфіги × 8 мов = 32 рядки) + qwen3-1.7b-base (3 × 8 = 24 рядки) — 56 рядків; V1 8/8 мов, `detok_raw_exact=32/32`, `ids_file_equals_hf_encode=32/32`; усі сирі лог-гейти (FA, CUDA KV, `graph_splits=2`, rot off force-disabled/`n_rot=0`, rot on iff-матриця, na нулі), `f16/f16` on=off побайтово для всіх мов, детермінізм 1.0/0.0; GGUF sha256 `a34f8c1a…` (Qwen2.5) і `b219eb26…` (Qwen3) та тензорні підписи збігаються з FLORES-фазою; `v2lite=pass` (модельний статус FLORES за `verdict_rule_notes@54e536c`).
- **s1v_2 COMPLETE** (`catdlia/tenzo-survey-e13-s1v-2`): 1402.5 с = 0.3896 GPU-год; llama-3.2-3b (3 конфіги × 8 мов = 24 рядки) + gemma-3-4b-pt (4 × 8 = 32 рядки; усі 3 rot-off виклики з q5_1/q4_0 + f16/f16) — разом 4 моделі / 112 рядків; V1 8/8 мов, `detok_raw_exact=32/32`, `ids_file_equals_hf_encode=32/32` (legacy `detok_exact`<32 у Llama-3.2-3B eng/ell/tur — як у FLORES-фазі, гейт за `detok_raw`); усі сирі лог-гейти (FA, CUDA KV, `graph_splits=2`, rot off force-disabled/`n_rot=0`, rot on iff-матриця, na нулі), `f16/f16` on=off побайтово для всіх мов, детермінізм 1.0/0.0; GGUF sha256 і тензорні підписи збігаються з FLORES-фазою; `v2lite=pass` (модельний статус FLORES за `verdict_rule_notes@54e536c`).
- **s1v_3 COMPLETE** (`catdlia/tenzo-survey-e13-s1v-3`): 1313.2 с = 0.3648 GPU-год; eurollm-1.7b (3 конфіги × 8 мов = 24 рядки; n_ctx 256/512; джерело — локальна копія T53, 7/7 sha256 перевірено) + llama-3.1-8b (3 × 8 = 24 рядки; n_ctx 256/512/768) — разом **6/6 моделей G, 160 рядків**; V1 8/8 мов (EuroLLM SPM: `detok_raw_equal_after_one_leading_space=32/32`, `ids_file_equals_hf_encode=32/32`; Llama-3.1-8B `detok_raw_exact=32/32`); усі сирі лог-гейти, `f16/f16` on=off побайтово, детермінізм 1.0/0.0, GGUF sha256/тензорний підпис = FLORES-фаза; `v2lite=pass` (модельний статус FLORES за `verdict_rule_notes@54e536c`). S1-V вимірювальний блок повний; вердикт — координатор.

## 3е. Набір S, EN+UK × сітка C — s_enuk_1 (2/6 моделей S-додаткових)

- **Qwen3-0.6B-Base:** V1 16/16 pass (відома особливість Qwen: `arb` 29/32, `hin` 18/32 лише щодо сирого тексту за Unicode-нормалізацією, `detok_raw_exact=32/32`), V2-lite `pass`: EN PPL 25.0041, UK 8.3838; HF-еталон legacy32 engine/HF EN 1.007053, UK 1.004844; GGUF Q8_0 sha256 `dbcecc40…`, audit `{F32:113, Q8_0:197}`; детермінізм 1.0/0.0; `f16/f16` on=off побайтово (n_ctx 256/512); rot on/off 5/6 пар × 2 кошики, `graph_splits=2`, `fa=1`, `kvdev=CUDA0`, KV-буфери 6/6 пар сітки C.
- **Llama-3.2-1B:** V1 16/16 pass, V2-lite `pass`: EN PPL 19.3276, UK 13.9349; HF-еталон legacy32 engine/HF EN 1.002022, UK 1.001842; GGUF Q8_0 sha256 `ea818662…`, audit `{F32:34, Q8_0:113}`; детермінізм 1.0/0.0; `f16/f16` on=off побайтово (n_ctx 256/512); rot on/off 5/6 пар × 2 кошики, `graph_splits=2`, `fa=1`, `kvdev=CUDA0`, KV-буфери 6/6 пар.
- **Таблиця:** `table_e13_survey.csv` — **1532 рядки, 8 моделей** (6 G × 248 + 2 S × 22), усі `v2lite=pass`; `kv_bytes_check.csv`: 481 блок, 481/481 match, 16 типів (K,V) покрито (нові моделі 6/6 пар сітки C), 8 моделей. `s_enuk_2` (Qwen3-4B-Base + SmolLM2-1.7B) — наступний запуск після звільнення GPU-слота.

## 3ж. Набір S, EN+UK × сітка C — s_enuk_2 (4/6 моделей S-додаткових)

- **Qwen3-4B-Base:** V1 16/16 pass (Qwen `arb` 29/32, `hin` 18/32 лише щодо сирого тексту, `detok_raw_exact=32/32`), V2-lite `pass`: EN PPL 17.1865, UK 4.9337; HF-еталон legacy32 engine/HF EN 1.000721, UK 1.000445; GGUF Q8_0 sha256 `5fae42d8…`, audit `{F32:145, Q8_0:253}`; детермінізм 1.0/0.0; `f16/f16` on=off побайтово (n_ctx 256/512); rot on/off 5/6 пар × 2 кошики, `graph_splits=2`, `fa=1`, `kvdev=CUDA0`, KV-буфери 6/6 пар сітки C.
- **SmolLM2-1.7B:** V1 16/16 pass (`detok_raw_exact=32/32` для всіх мов), V2-lite `pass`: EN PPL 17.1470, UK 5.0179; HF-еталон legacy32 engine/HF EN 0.999529, UK 1.002307; GGUF Q8_0 sha256 `2982fa93…`, audit `{F32:49, Q8_0:169}`; детермінізм 1.0/0.0; `f16/f16` on=off побайтово (n_ctx 256/1024); rot on/off 5/6 пар × 2 кошики, `graph_splits=2`, `fa=1`, `kvdev=CUDA0`, KV-буфери 6/6 пар.
- **Таблиця:** `table_e13_survey.csv` — **1576 рядків, 10 моделей** (6 G × 248 + 4 S × 22), усі `v2lite=pass`; `kv_bytes_check.csv`: 533 блоки, 533/533 match, 16 типів (K,V) покрито (нові моделі 6/6 пар сітки C). `s_enuk_3` (Gemma-3-1B-PT + OLMo-2-0425-1B) запущено.

## 3з. Набір S, EN+UK × сітка C — s_enuk_3 (частково: OLMo-2-0425-1B; Gemma-3-1B-PT retry)

- **OLMo-2-0425-1B:** V1 16/16 pass (`detok_raw_exact=32/32` для всіх мов), V2-lite `pass`: EN PPL 20.1176, UK 13.2109; HF-еталон fp32 engine/HF EN 1.000842, UK 0.998736; GGUF Q8_0 sha256 `aa9526cc…`, audit `{Q8_0:114, F32:65}`; детермінізм 1.0/0.0; `f16/f16` on=off побайтово (n_ctx 256/768); rot on/off 5/6 пар × 2 кошики, `graph_splits=2`, `fa=1`, `kvdev=CUDA0`, KV-буфери 6/6 пар сітки C.
- **Gemma-3-1B-PT:** помилка до даних у конвертації: `FileNotFoundError: .../gemma-3-1b-pt/model-00001-of-00002.safetensors`. Причина: у дзеркалі `unsloth/gemma-3-1b-pt@34a98bf3` є застарілий `model.safetensors.index.json`, який посилається на два шарди, тоді як фактичний файл ваг — один `model.safetensors` (sha256 `ee5250f6…`, збігається з `survey_models.json`). Виправлено: job-генератор додає `ignore_patterns=["model.safetensors.index.json"]` для цієї моделі; створено retry-ядерце `tenzo-survey-e13-s-enuk-3b` (лише Gemma-3-1B-PT). Рядків Gemma немає.
- **Таблиця (після s_enuk_3):** `table_e13_survey.csv` — **1598 рядків, 11 моделей** (6 G × 248 + 5 S × 22); `kv_bytes_check.csv`: 559 блоків, 559/559 match, 16 типів (K,V) покрито (OLMo 6/6 пар сітки C).
- **s_enuk_3b (retry Gemma-3-1B-PT) COMPLETE:** `catdlia/tenzo-survey-e13-s-enuk-3b`, 527.1 с = 0.1464 GPU-год; V1 16/16 pass (`detok_raw_exact=32/32`), V2-lite `pass`: EN PPL 20.0971, UK 12.7733; HF-еталон legacy32 engine/HF EN 1.000127, UK 1.000246; GGUF Q8_0 sha256 `2d28bf6c…`, audit `{F32:157, Q8_0:183}`; детермінізм 1.0/0.0; `f16/f16` on=off побайтово (n_ctx 256/512); rot on/off 5/6 пар × 2 кошики, `graph_splits=2`, `fa=1`, `kvdev=CUDA0`, KV-буфери 6/6 пар сітки C. Таблиця — **1620 рядків, 12 моделей**; `kv_bytes_check.csv`: 585 блоків, 585/585 match, 16 типів (K,V).

## 3и. Розширені мови × сітка C на наборі G — ext_g_1 (2/6 моделей G)

- **Qwen2.5-1.5B, Qwen3-1.7B-Base:** task `C_ext7` (7 розширених мов `fra, kaz, fin, kat, arb, hin, zho` × 11 конфігурацій сітки C), 2×T4 parallel; обидві моделі V1 16/16 pass (Qwen `arb` 29/32, `hin` 18/32 щодо сирого тексту, `detok_raw_exact=32/32`), V2-lite `pass` (модельний статус FLORES-фази), усі сирі лог-гейти/`f16/f16` on=off/`graph_splits=2`/KV 6/6 пар сітки C на кошиках `n_ctx` 512/768/1024/1280.
- **ext_g_2 (Llama-3.2-3B + Gemma-3-4B-PT) COMPLETE:** `catdlia/tenzo-survey-e13-ext-g-2`, 3059.2 с = 0.8498 GPU-год; V1 16/16, V2-lite `pass`, усі сирі лог-гейти/`f16/f16` on=off/`graph_splits=2`/KV 6/6 пар сітки C (Llama: 3 кошики n_ctx 512/768/2304; Gemma: 1 кошик 512).
- **Таблиця:** `table_e13_survey.csv` — **1928 рядків, 12 моделей** (G: 4×325 + 2×248; S: 6×22); `kv_bytes_check.csv`: 729 блоків, 729/729 match, 16 типів (K,V) покрито. `ext_g_3` не запускався: тижнева квота акаунта вичерпана (0.03 год лишилось).

## 4. Стан ядер

- `tenzo-e13-build`: COMPLETE, 0.5559 GPU-год.
- `tenzo-survey-e13-hfref-m1_g6` + `hfref-eurollm`: 6/6 HF-еталонів G у `results/2026-12-20_e13_gpu/hfref/` (legacy32 для Qwen/Llama/Gemma/EuroLLM, fp32 для OLMo-2 у S-партії).
- `tenzo-survey-e13-m1`: COMPLETE (1.0754 GPU-год), 248 рядків.
- `tenzo-survey-e13-m2`: COMPLETE (1.7073 GPU-год), Qwen3-1.7B + Llama-3.2-3B, +496 рядків.
- `tenzo-survey-e13-m3`: ERROR (1.3434 GPU-год): Gemma-3-4B-PT COMPLETE (+248 рядків), EuroLLM-1.7B failed before data (dataset not attached; fixed).
- `tenzo-survey-e13-m4`: COMPLETE (1.6268 GPU-год): EuroLLM-1.7B + Llama-3.1-8B, +496 рядків; G_main 6/6, 1488 рядків.
- `tenzo-survey-e13-hfref-m2-s6`: COMPLETE (CPU, 0 GPU-год): HF-еталони всіх 6 моделей S-додаткових; 12/12 hfref наборів.
- `tenzo-survey-e13-s1v-1`: COMPLETE (0.3067 GPU-год), 56 рядків S1-V (Qwen2.5-1.5B + Qwen3-1.7B-Base), усі гейти pass.
- `tenzo-survey-e13-s1v-2`: COMPLETE (0.3896 GPU-год), +56 рядків S1-V (Llama-3.2-3B + Gemma-3-4B-PT), усі гейти pass; разом S1-V 112 рядків / 4 моделі.
- `tenzo-survey-e13-s1v-3`: COMPLETE (0.3648 GPU-год), +48 рядків S1-V (EuroLLM-1.7B + Llama-3.1-8B); S1-V повний 160 рядків / 6 моделей G.
- `tenzo-survey-e13-s-enuk-1`: COMPLETE (0.1742 GPU-год): Qwen3-0.6B-Base + Llama-3.2-1B, grid C × EN/UK, +44 рядки (1532 усього).
- `tenzo-survey-e13-s-enuk-2`: COMPLETE (0.2239 GPU-год): Qwen3-4B-Base + SmolLM2-1.7B, grid C × EN/UK, +44 рядки (1576 усього).
- `tenzo-survey-e13-s-enuk-3`: ERROR (0.1490 GPU-год): OLMo-2-0425-1B COMPLETE (+22 рядки, 1598 усього), Gemma-3-1B-PT failed before data in convert (stale index in mirror; fixed).
- `tenzo-survey-e13-s-enuk-3b`: COMPLETE (0.1464 GPU-год), retry Gemma-3-1B-PT alone (+22 рядки); S EN+UK повний 6/6, 1620 рядків / 12 моделей.
- `tenzo-survey-e13-ext-g-1`: COMPLETE (0.7682 GPU-год): Qwen2.5-1.5B + Qwen3-1.7B-Base, C_ext7, +154 рядки (1774 усього).
- `tenzo-survey-e13-ext-g-2`: COMPLETE (0.8498 GPU-год): Llama-3.2-3B + Gemma-3-4B-PT, C_ext7, +154 рядки (1928 усього); усі гейти pass.
- **Не запускалися через тижневу квоту акаунта (0.03 год до оновлення 26.12):** `ext_g_3`, `s_rest_1..3`, `jpn_1..3`. Продовжити після оновлення квоти або за рішенням власника.

## 5. Що не заявляється

Нічого про вердикти S1–S4, про моделі поза виміряними клітинками, про причинність, про інші пристрої; жодних висновків до проходження гейтів і появи повного блоку.
