# E13-GPU — звіт сесії (набори G і S, Kaggle T4)

## Що готово / що далі (коротко)

- Гілка `agent2/2026-12-20-e13` опублікована на origin; план координатора (`origin/claude/2026-12-20-e13@8842de2`, sha256 `3f8aea8b…`) не дублюється — посилання в `results/2026-12-20_e13/PLAN_REF.md`; поправка S-A1 — у `results/2026-12-20_e13/SURVEY_AMENDMENT.md` (до даних: хеш плану, ревізії/дзеркала, гейти, порядок, попередня оцінка).
- Збірка `catdlia/tenzo-e13-build` (CUDA sm_75, `GGML_CUDA_FA_QUANTS` = усі 16 пар `{f16,q8_0,q5_1,q4_0}²`) **завершена**: 2001.3 с = **0.5559 GPU-год**; `kernel_meta_build.json`.
- V2-lite HF-еталони (CPU, 0 GPU-год) для всіх 6 моделей набору G зібрано й закомічено в `results/2026-12-20_e13_gpu/hfref/` (m1_g6 дав 5 моделей; EuroLLM-1.7B окремим ядром після виправлення шляху до приватного датасету).
- Перше вимірювальне ядро `catdlia/tenzo-survey-e13-m1` (Qwen2.5-1.5B, G_main: 8 мов × сітка G = 31 конфігурація, rot on/off, A3.1 n_ctx check, V1 на 16 мовах) **запущено** 21.12 ~22:59 EET; чекаємо завершення.
- Далі: після m1 — виміряна оцінка GPU-год (S-A2), ingest/гейти/таблиця/коміт; потім решта G_main, S EN+UK, розширені G, решта S, японська.

## Витрати GPU (оновлюється після кожного ядра)

| Ядро | Дата | Секунди | GPU-год | Разом | Примітка |
|---|---:|---:|---:|---:|---|
| `tenzo-e13-build` | 21.12 | 2001.3 | 0.5559 | 0.5559 | CUDA збірка, 16 пар FA |
| `tenzo-survey-e13-hfref-m1_g6` | 21.12 | 718.4 | 0.0000 | 0.5559 | CPU, 5/6 HF-еталонів |
| `tenzo-survey-e13-hfref-eurollm` | 21.12 | 141.5 | 0.0000 | 0.5559 | CPU, EuroLLM-1.7B, шлях виправлено |
| `tenzo-survey-e13-m1` | 21.12 | — | — | — | запущено 22:59 EET |

Тижнева квота акаунта (45 год, оновлення 26.12): за `kaggle quota` на 22:58 EET використано 10.75 год, лишилось 34.25 год; бюджет E13 ≤ 60 GPU-год (A3.4).

## 1. Реєстр, ids, amendment

- ids/ids_meta/`e13_registry.py`/`e13_make_ids.py` — дослівні копії `origin/claude/2026-12-20-e13@d153fad` (усі 128 файлів ids перевірено за хешами; EN/UK контролі T53/survey/realkv).
- `results/2026-12-20_e13/survey_models.json` — репозиторії, `hf_revision`, sha256 шардів, BOS, `vocab_rows`, архітектура, PPL-межі для 12 моделей; gated-дзеркала `unsloth/*` звірено з офіційними репо за LFS sha256 (Llama-3.2-3B, Gemma-3-4B-PT, Llama-3.1-8B, Llama-3.2-1B, Gemma-3-1B-PT).
- EuroLLM-1.7B (gated) — приватний Kaggle dataset `catdlia/tenzo-e13-eurollm` з локальної копії T53 (sha256 усіх файлів перевіряється в ядрі); шлях монтування в Kaggle виявився `/kaggle/input/datasets/catdlia/tenzo-e13-eurollm` (шаблон тепер шукає його fallback-ом).
- Сирий текст вікон — приватний Kaggle dataset `catdlia/tenzo-e13-texts` (`e13_flores16_texts.json`), звірено з `ids_meta.json` (той самий архів FLORES `b8b0b767…`); у git лише ids/хеші.

## 2. Гейти (записані до даних)

- V1: `ids_file_equals_hf_encode=32/32`, `detok_raw` = HF decode (±1 провідний пробіл), `n_vocab=vocab_rows`; заувага про Qwen `arb`/`hin`: `hf_decode_exact` 29/32 і 18/32 через Unicode-нормалізацію в `ids_meta.json`, за правилом «як у T53/survey» це не провал V1 (деталі в S-A1).
- V2-lite: PPL-межі, детермінізм `f16/f16` на вікнах 0–1, `fa=1`, KV на CUDA, сталий `graph_splits`, rot-гейт у сирому лозі, повне покриття 16 (G) / 6 (C) пар KV-буферів, GGUF audit+sha256, HF-еталон на 2 вікнах (ratio ∈ [0.99,1.01]).
- rot-off: у сирому лозі кожного виклику `attention rotation force disabled (LLAMA_ATTN_ROT_DISABLE)`, `n_rot_k = n_rot_v = 0`; rot-on: iff-матриця за типами K/V (`n_rot_k > 0 ⇔ K квантований`); `f16/f16` on = off: off-виклик містить `f16/f16`, `w`/`lp` побайтово рівні для всіх мов кошика; журнали не обрізаються за кількістю рядків (лише фільтр per-layer шуму; хеш і кількість рядків сирого логу в `kernel_meta`).
- A3.1 `n_ctx`: кожна пара (модель, мова) має header `n_ctx` = значенню A1; на m1 додатково `nctx_check` (EN при 256 і 1280, ratio ∈ [0.9999,1.0001]).

## 3. Стан ядер і результати

- `tenzo-e13-build`: COMPLETE, 0.5559 GPU-год, усі 16 пар FA у прапорцях збірки, `libggml-cuda.so` 92 MB, `llamacpp_score`/`llamacpp_tok`.
- `tenzo-survey-e13-hfref-m1_g6`: ERROR (але 5/6 моделей готові: qwen2.5-1.5b, qwen3-1.7b-base, llama-3.2-3b, gemma-3-4b-pt, llama-3.1-8b; EuroLLM упав на шляху до локального датасету); результати закомічено.
- `tenzo-survey-e13-hfref-eurollm`: COMPLETE, 141.5 с (CPU), EuroLLM-1.7B HF-еталон; 6/6 еталонів G готові.
- `tenzo-survey-e13-m1`: у черзі/виконується (Qwen2.5-1.5B, G_main).
- Реальних E13 rel-рядків ще не прочитано; вердикти S1–S4 не рахуються (це координатор).

## 4. Що не заявляється

Нічого про вердикти S1–S4, про моделі поза виміряними клітинками, про причинність, про інші пристрої; жодних висновків до проходження гейтів і появи повного блоку.
