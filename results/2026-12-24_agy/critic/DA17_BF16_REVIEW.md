# Оцінка поправки D-A17: перехід генерації з `legacy32` на `bf16` (до коду `ds`)

**Дата:** 25.12.2026  
**Контекст:** зупинка D-A17 до даних (`PLAN.md`, `032a6c6a`, `core_cloud_33`): жодного перекладу не згенеровано (`0.68 units`); на `gemma-2-9b-it` prefill-гейт `u16` дав KL `0.00312` проти `0.00276` у `bits_measure.py` (`max_abs_diff = 7.9e-3` при допуску `1e-5`); вартість `legacy32` для трьох пар без 9B — `172 units` при межі `35`.

## Вердикт: **`ЗГОДЕН ЗА 4 УМОВ`**
Перехід на `bf16` є легітимною поправкою **до будь-яких даних** (жоден переклад не бачили, причина — вартість і провал гейту). У реальному інференсі перекладу моделі працюють саме в `bf16`/`fp16`, а для `u8` (крок `1/7` діапазону) і `u16` (крок `1/15`) похибка квантування значно більша за `bf16` eps (`~0.008`).

---

## Умова 1 — спершу пояснити `7.9e-3` (+13% середньої KL) на `gemma-2-9b-it`
На маленькій `Gemma2Config` із `attn_logit_softcapping=50.0` і `final_logit_softcapping=30.0` (`transformers 4.57.6`, CPU, `legacy32`) розбіжність **не відтворюється**:
- `u16`: `max_abs_diff = 1.02e-9` (`0.00014470838` vs `0.00014470839`),
- `u8`: `max_abs_diff = 1.12e-9` (`0.00071387618` vs `0.00071387620`).

Систематичний зсув **середньої** KL на `+13%` (`0.00312` vs `0.00276`) — це не випадкове округлення, а ймовірний баг або розбіжність шляхів (`use_cache=True` / `DynamicCache` проти `use_cache=False` + `MainHook` на `transformers 5.x` / `gemma-2-9b-it`, `dtype` у `cache.update`, або `B=2` проти `B=1`).

**Вимога:** до старту в `bf16` `ds` має діагностувати причину `7.9e-3` на `gemma-2-9b-it` (перевірити `fp` prefill `QuantizedKVCache(None)` vs `Meter` `fp`, `B=1 MainHook` vs `B=1 QuantizedKVCache`, `k/v/q.dtype` і пошарову різницю `h_l`), інакше цей баг може мовчки переїхати в `bf16`.

---

## Умова 2 — дизайн режиму `bf16` і сумісність
- Додати режим `"bf16"` в `HFRunner`: ваги й активації в `bf16`, без `_upcast_non_linear` і `_install_fp32_linear_cast`; `disable_tf32()` зберегти. `UQuantizer._q` і `MainHook._u` як і раніше рахують Адамара та сітку `u8`/`u16` у `fp32` і повертають `bf16`; `runner.logits()`, `softmax` і KL у гейтах рахувати в `fp32`/`fp64` (із `softcap`).
- Усі три схеми (`fp`, `u16`, `u8`) для проби й обох моделей пари працюють **суворо в `bf16`** (без змішування з `legacy32`). У `meta.json` записувати `"regime": "bf16"`, а `analyze_main` і `check_probe_gates` мають перевіряти однаковість `regime` по всіх клітинках пари.
- Перевірити `reference_generate`: `lm_head` у `model.generate` має збігатися з `GEN.generate_batch(..., scheme="fp")` у `bf16` (`if runner.regime != "fp32" and lm is not None:`).
- Режим `legacy32` у `bits_measure.py` для всіх таблиць KL не змінюється. У `PLAN.md` і статті явно зафіксувати `bf16` для D-A17 (і не трактувати `ΔchrF(bf16)` як тотожний `ΔchrF(legacy32)`).

---

## Умова 3 — що саме мають показувати гейти в `bf16`
1. **`prefill_kl` у `bf16` (проти еталона того самого `bf16`):** `MainHook` у `bf16` (бажано `B=1` для `fp` і `B=1` для `u<L>`, щоб виключити `B=2` vs `B=1` GEMM-хвіст) проти `GEN.prefill_logits` (`QuantizedKVCache`) у `bf16`, KL у `fp64`. Поріг: **`max_abs_diff < 1e-5`** (окремо перевіряти `fp` prefill parity `max|lp_cache_fp - lp_meter_fp| < 1e-5`; якщо лишається `B=2` vs `B=1`, обґрунтувати й тримати `< 1e-4`, але краще `B=1` і `1e-5`).
2. **Звірка `bf16` проти `legacy32` (описово + анти-баг охорона):** на короткій послідовності (64 токени) для базової моделі кожної родини (або кожної моделі на старті) записати в `meta.json` `mean_kl_bf16`, `mean_kl_legacy32` і `ratio = mean_kl_bf16 / mean_kl_legacy32` для `u16` і `u8`. Анти-баг поріг здорового глузду: **`0.75 <= ratio <= 1.35`** (якщо `bf16` зміщує KL удвічі або занулює — стоп!).
3. **`no_double_quant`, `fp_parity`, `batch_repro` у `bf16` без послаблень:** `max_prefix_diff == 0.0`, точні `calls`/`tokens`, `double_quant_detectable == True`; `fp_parity` `max_token_diff == 0` проти HF `model.generate` (`bf16`, eager, greedy); `batch == single` (left-pad) і побайтова відтворюваність для `fp` і `u8` у `bf16`.
4. **Проба часу/вартості в `bf16`** на старті, щоб підтвердити вкладання в межу `35 units`.

---

## Умова 4 — повторна рецензія коду `ds` до запуску `cloud`
Оновлені `python/tenzo/kv/runners.py` та `scripts/bits_da17.py` ідуть на повторну рецензію до запуску `cloud`, із CPU `selftest` у `bf16` для `Llama`, `Mistral`, `Gemma2` та `Gemma3`.
