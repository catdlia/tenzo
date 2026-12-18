# `tenzo.kv`: звіт нічної сесії 2026-12-18

Гілка `claude/2026-12-18-kvlib`, worktree `../tenzo-kvlib`, база `0ae487c`. **Проміжна версія** (оновлюється після кожного блоку).

## 1. Стан

| Блок | Стан |
|---|---|
| K0 розвідка | зроблено |
| K1 пакет `tenzo.kv` | зроблено |
| K2 регресія | **PASS** (R1–R5), §3 |
| K3 Kaggle | база: **PASS** (повторний smoke після поправки A1); квантована схема: **FAIL**, заздалегідь передбачений вихід 2; §4 |
| K4 Colab | ноутбук готовий: `notebooks/colab_kv_eval_7b.ipynb` |
| K5 попередня реєстрація | `## Plan` закомічено (`4f84f62`) до будь-яких даних; поправки A1, A2 закомічені до даних H5/H4b/H6 |
| K6 прогони | H5 і H4b на Kaggle запущені; H6 ще ні |

## 2. Пакет

- **Де:** `python/tenzo/kv/` і `pyproject.toml` у корені. Вибрано src-layout `python/`, щоб каталог репо не міг затінити встановлений пакет і щоб Python-код лежав окремо від C++.
- **Модулі:** `schemes` (порт `kv_ptq`), `attention` (одна реалізація `tenzo_kv` у реєстрах attention і масок HF), `runners` (`HFRunner`, `BitNetRunner`), `scoring`, `data`, `cli`.
- **Встановлення:** `pip install -e .` (для `--device-map` — `pip install -e ".[gpu]"`).
- **Старі скрипти** (`run_h3_flores.py` та інші) і `tools/reference/` не змінювались: вони є походженням закомічених чисел.

## 2а. Як запустити

**Локально або на будь-якій GPU-машині** (деталі: `python/README.md`):

```bash
pip install -e .        # з кореня репо
python -m tenzo.kv.cli --model Qwen/Qwen2.5-0.5B --name q --device cuda --dtype fp32 \
    --ids en=results/2026-11-24_agent2/H3/flores_qwen_en.ids --ids uk=results/2026-11-24_agent2/H3/flores_qwen_uk.ids \
    --schemes fp,S3+s4r32 --out /tmp/out --check
```

**Kaggle** (T4×2; приватний датасет `catdlia/tenzo-kv-windows`; коміт має бути запушений):

```bash
python scripts/kaggle_push.py notebooks/kaggle_jobs/h5.json --dir <тимчасовий каталог>
kaggle kernels status catdlia/tenzo-kv-h5
kaggle kernels output catdlia/tenzo-kv-h5 -p <каталог>   # <job out>/ копіюється в results/2026-12-18_kvlib/
python scripts/analyze_kvlib_h5_h4b.py                    # H5, H4b
python scripts/kvlib_h6_belebele.py analyze --dir results/2026-12-18_kvlib/h6/qwen2.5-1.5b
```

**Colab (запускає власник):** відкрити `notebooks/colab_kv_eval_7b.ipynb`, вибрати A100, *Run all*; інструкція, час і units — у першій клітинці.

## 3. Регресія (K2)

| Перевірка | Результат |
|---|---|
| R1 `test_kv_ptq_head_dim.py` | PASS |
| R2 `schemes` проти `kv_ptq@0ae487c` (222 випадки, `bits()` у 5 контекстах для D=64 і 128) | PASS, `torch.equal` |
| R3 golden BitNet `S3+s4r32`, FLORES-32 вікна 0–3, EN/UK | **побайтово** (header, `w`, `lp`) |
| R4 EuroLLM-1.7B, `HFRunner` `legacy`, `fp` / `tenzo_int8` / `S3+s4r32`, вікна 0–3 | **побайтово 6/6** у `.venv` (torch 2.13.0, tf 5.14.1) і в системному Python (torch 2.11.0, tf 4.57.6) |
| R5 B=1 проти layer-major, `fp` і `S3+s4r32` | max \|Δlp\| = 0.0 в обох середовищах |

Контроль: старий `run_h3_flores.py` у системному середовищі відтворює закомічені EuroLLM-рядки побайтово. Файли: `regression/`.

Додатково: `python/tests/test_hf_runner_tiny.py` (крихітні Llama, Qwen2, OLMo2, Mistral зі sliding window, Gemma2, обидва режими): паритет, каузальність, INT8-вікно — PASS.

## 4. K3: паритет T4 ↔ CPU

**Перший smoke** (`Qwen2.5-0.5B`, вікна 0–3, режим `fp32`, коміт `b3bf1cc`; `smoke/cpu`, `smoke/t4`, `smoke/parity_t4_cpu.json`):

| Правило | Допуск | Виміряно | Результат |
|---|---|---|---|
| база `fp`, \|ΔNLL\| вікна | ≤ 1e-3 нат | EN 0.0098, UK 0.0224 | **FAIL** |
| `S3+s4r32`, \|ΔNLL\| вікна | ≤ 0.05 нат | EN 3.11, UK 13.81 | **FAIL** |
| `S3+s4r32`, різниця pooled rel | ≤ 0.02 п.п. | EN +0.10, UK −0.27 | **FAIL** |

**Причини** (`smoke/diagnose_parity.py` / `.json`):
- **База.** fp32 `log_softmax` на CPU по словнику з 151 936 токенів зміщує кожен токен на +5·10⁻⁵ відносно fp64. T4 збігається з CPU, нормалізованим у fp64: середня різниця < 4·10⁻⁷ на токен, \|ΔNLL\| вікна ≤ 3.5·10⁻⁴. Forward-прохід на пристроях однаковий; неточна сторона — CPU.
- **Квантована схема.** `S3+s4r32` на цій моделі хаотично чутлива: відносний шум 10⁻⁶ на ембедингах на тому самому CPU зсуває NLL вікна на величину до 40.6 нат (база — ≤ 2·10⁻⁴). Різниця T4↔CPU не більша за цей власний шум. Тож per-window NLL квантованої схеми не відтворюваний між пристроями в принципі.

**Повторний smoke** (коміт `96ac756`: у режимі `fp32` `log_softmax` тепер у fp64; допуски ті самі; `smoke/cpu_a1`, `smoke/t4_a1`, `smoke/parity_t4_cpu_a1.json`):

| Правило | Допуск | Виміряно | Результат |
|---|---|---|---|
| база `fp`, \|ΔNLL\| вікна | ≤ 1e-3 нат | EN 0.0002, UK 0.0003 | **PASS** |
| `S3+s4r32`, \|ΔNLL\| вікна | ≤ 0.05 нат | EN 3.13, UK 13.83 | **FAIL** |
| `S3+s4r32`, різниця pooled rel | ≤ 0.02 п.п. | EN +0.10, UK −0.27 (rel: EN 21.84% CPU / 21.94% T4, UK 109.22% / 108.94%) | **FAIL** |

За закоміченою таблицею це вихід «база проходить, квантована ні»: H5/H4b можна запускати, але квантовані числа з GPU не взаємозамінні з CPU. Тому H5/H4b додатково мають **числову репліку** (шум 10⁻⁶ на ембедингах, seed 1); вердикт на репліці подається поруч із основним і нічого не вирішує.

## 5. Знахідки по дорозі (важливі для статті)

1. **Старі HF-прогони не рахували «в fp32».** Ваги bf16, кожен `Linear` рахується в fp32 і повертається в bf16, тож активації, Q/K/V і матричні добутки attention — bf16. У пакеті це режим `legacy`; режим `fp32` — повністю fp32. `paper/method_draft.md:11` варто уточнити.
2. **Закомічені HF-скори рахував системний Python** (torch 2.11.0+cpu, transformers 4.57.6), а не `.venv` (torch 2.13.0, transformers 5.14.1). Старий `run_h3_flores.py` у `.venv` не запускається (`create_causal_mask` перейменував аргумент).
3. **`paper/method_draft.md:11` називає `head_dim=64` для EuroLLM-1.7B;** насправді 128 (`config.json`).
4. **EuroLLM-1.7B тепер gated на HF** (`gated=auto`), тож на Kaggle і Colab не завантажується.
5. **Qwen2.5-0.5B має `head_dim` 64,** а 1.5B/3B/7B — 128. Це конфаунд H5, записаний у `## Plan`.

## 6. Що не можна заявляти

- Що per-window NLL квантованої схеми `S3*` відтворюється між пристроями: ні, і навіть не відтворюється на одному CPU при шумі 10⁻⁶. Порівнювати можна лише pooled-статистики, і лише з виміряною різницею.
- Що GPU-результати тотожні CPU: виміряно тільки на `Qwen2.5-0.5B`, 4 вікна; для бази \|ΔNLL\| вікна ≤ 3·10⁻⁴ нат, для квантованої — ні.
- Що режими `legacy` і `fp32` взаємозамінні.
- Вердикти поза закоміченими правилами або на неповних даних.

## 7. Питання до власника

1. Хаотичність `S3+s4r32` виміряна на Qwen2.5-0.5B. Чи перевірити те саме на закомічених числах EuroLLM і BitNet зі статті (4 вікна з шумом 10⁻⁶, приблизно 5–10 хв CPU)? У списку задач цього не було, тому не робилось.
2. `paper/method_draft.md:11`: уточнити режим bf16/fp32 і `head_dim` EuroLLM (128, не 64).
3. У кеші HF на ноуті лишився неповний blob (626 MB, `~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B/blobs/*.incomplete`) від перерваного мною завантаження. Я нічого не видаляю; його можна прибрати вручну.

## 8. Decision log

1. `.venv` у worktree: власний venv із `.pth`, що додає `site-packages` основного `.venv` лише для читання. В основне дерево нічого не ставилося.
2. `head_dim`, маски й пристрої: `hadamard` має CPU-копію за `(d, seed)` і кеш за `(dtype, device)`; маски створюються на пристрої ключів.
3. `HFRunner` відмовляється від `tenzo_tl1`: ця схема квантує ще й запит, а старий HF-шлях цього не робив.
4. Layer-major лише для llama / qwen2 / olmo2 у режимі `legacy`; в інших випадках один повний forward на послідовність.
