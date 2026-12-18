# `tenzo.kv`: звіт нічної сесії 2026-12-18

Гілка `claude/2026-12-18-kvlib`, worktree `../tenzo-kvlib`, база `0ae487c`. **Проміжна версія** (оновлюється після кожного блоку).

## 1. Стан

| Блок | Стан |
|---|---|
| K0 розвідка | зроблено |
| K1 пакет `tenzo.kv` | зроблено |
| K2 регресія | **PASS** (R1–R5), деталі в §3 |
| K3 Kaggle | датасет і запускач готові; smoke ще не запускався |
| K4 Colab | ноутбук готовий (коміт у ньому ще треба зафіксувати) |
| K5 попередня реєстрація | закомічено (`4f84f62`) до будь-яких даних |
| K6 прогони | ще не було |

## 2. Пакет

- **Де:** `python/tenzo/kv/` і `pyproject.toml` у корені. Вибрано src-layout `python/`, щоб каталог репо не міг затінити встановлений пакет і щоб Python-код лежав окремо від C++.
- **Модулі:** `schemes` (порт `kv_ptq`), `attention` (одна реалізація `tenzo_kv` у реєстрах attention і масок HF), `runners` (`HFRunner`, `BitNetRunner`), `scoring`, `data`, `cli`.
- **Встановлення:** `pip install -e .` (для `--device-map` — `pip install -e ".[gpu]"`).
- **Старі скрипти** (`run_h3_flores.py` та інші) і `tools/reference/` не змінювались: вони є походженням закомічених чисел.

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

## 4. Знахідки по дорозі (важливі для статті)

1. **Старі HF-прогони не рахували «в fp32».** Ваги bf16, кожен `Linear` рахується в fp32 і повертається в bf16, тож активації, Q/K/V і матричні добутки attention — bf16. У пакеті це режим `legacy`; режим `fp32` — повністю fp32. `paper/method_draft.md:11` варто уточнити.
2. **Закомічені HF-скори рахував системний Python** (torch 2.11.0+cpu, transformers 4.57.6), а не `.venv` (torch 2.13.0, transformers 5.14.1). Старий `run_h3_flores.py` у `.venv` не запускається (`create_causal_mask` перейменував аргумент).
3. **`paper/method_draft.md:11` називає `head_dim=64` для EuroLLM-1.7B;** насправді 128 (`config.json`).
4. **EuroLLM-1.7B тепер gated на HF** (`gated=auto`), тож на Kaggle і Colab не завантажується.
5. **Qwen2.5-0.5B має `head_dim` 64,** а 1.5B/3B/7B — 128. Це конфаунд H5, записаний у `## Plan`.

## 5. Decision log

1. `.venv` у worktree: власний venv із `.pth`, що додає `site-packages` основного `.venv` лише для читання. В основне дерево нічого не ставилося.
2. `head_dim`, маски й пристрої: `hadamard` має CPU-копію за `(d, seed)` і кеш за `(dtype, device)`; маски створюються на пристрої ключів.
3. `HFRunner` відмовляється від `tenzo_tl1`: ця схема квантує ще й запит, а старий HF-шлях цього не робив.
4. Layer-major лише для llama / qwen2 / olmo2 у режимі `legacy`; в інших випадках один повний forward на послідовність.
