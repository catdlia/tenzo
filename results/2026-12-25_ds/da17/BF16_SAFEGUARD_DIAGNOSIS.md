# D-A17: діагностика червоного запобіжника bf16/legacy32

Дата: 26.12.2026. Гілка `agent2/2026-12-25-ds` (коміт ds, лише CPU, без змін `scripts/`, `python/tenzo/kv/`,
`paper/`, `release/`). Об'єкт: `1cb5ff03` на A100, `gemma-2-9b-it`, `ukr`, перші 64 токени першого промпта:
`u16` KL `0.001817` (bf16) vs `0.004522` (legacy32) = `0.40×`, `u8` `0.016487` vs `0.009549` = `1.73×`,
`fp_prefill 0.0`, межі `[0.75, 1.35]`. Лог: `~/tenzo-refs/bits-raw/_colab_da17/step1.log`.

Перевірки нижче — статичний аудит коду + CPU-тести `diagnose_guard.py` на маленькій Gemma-2 (2 шари, head_dim 32,
`query_pre_attn_scalar=32`, `attn_logit_softcapping=50`, `final_logit_softcapping=30`, `sliding_window=16`,
чергування sliding/full layers) під transformers `4.57.6` і `5.14.1` (обидва: `RESULT: PASS (13/13 checks)`),
`scripts/bits_da17.py selftest` 80/80 в обох середовищах, і синтетичний sweep `guard_outlier_sweep.py`.
Ваги/GPU для 9B на локальному CPU недоступні; відтворити числа 9B без картки неможливо.

## 1. Токени, `position_ids`, `attention_mask`, `past_key_values`

- `gate_regime_bf16_vs_legacy32` двічі викликає `BM.Meter.window(seq, ["fp", sch], BM.MainHook(["fp", sch], ...))`
  на **тому самому** `seq_gate` (64 токени першого промпта). `Meter.hidden` будує `inp = torch.tensor([seq] * 2)`,
  передає `inner(input_ids=inp, use_cache=False)`, **без** `position_ids`, `attention_mask` і `past_key_values`.
- Spy на `runner.inner`: 4 виклики (bf16 u16, bf16 u8, legacy32 u16, legacy32 u8), `input_ids` у всіх
  однакові, shape `(2, 64)`, обидва режими `['bf16', 'legacy32']`; жодного прихованого cache/DynamicCache
  (перевірено окремо: prefill через `QuantizedKVCache` дає ті самі логіти, що `use_cache=False`, maxdiff `0.0`).
- Отже, токени й позиції ідентичні: `position_ids` виводяться HF як `0..63` для обох рядків у кожному режимі;
  маска причинності однакова; довжина 64 < `sliding_window=4096` (Gemma-2-9B) і 16 (tiny; там теж перевірено з
  довжиною 24).

## 2. Квантизатор у fp32 в обох режимах

- `python/tenzo/kv/attention.py::attention_forward`: перед хуком явно `res = hook(key.float(), value.float(), ...)`,
  тобто і `bf16`, і `legacy32` передають у `MainHook` **fp32** (spy: 8/8 викликів хука мають
  `('torch.float32', 'torch.float32')`).
- `bits_measure.py::MainHook._u`: при fp32-вході `rotation(x)` повертає fp32-матрицю Адамара
  (`schemes.hadamard_like` кешує за dtype), `y = x @ R`, `uniform_levels` з fp32 `self.n`, `q @ R.T` — усе fp32.
  Раннього касту в bf16 усередині `k/v`/обертання/сітки немає; каст назад у dtype запиту відбувається вже в
  `attention_forward` після хука (і це активації bf16 за схемою режиму).
- `generate.py::UQuantizer._q`: явно `xf = x.float()`, fp32-обертання/сітка, повернення `.to(orig)`; тест
  `uquantizer_fp32_then_cast_bf16` точний (`torch.equal` із ручним fp32-обчисленням + каст у bf16).
- Тому гіпотеза «квантизатор рахує у bf16 в одному з режимів» відпадає.

## 3. Еталон кожного режиму — власний fp

- `gate_regime_bf16_vs_legacy32` викликає `Meter.window` на одному й тому самому `runner` до і після
  `enter_legacy32()`; у кожному виклику рядок 0 — `"fp"` того самого режиму, рядок 1 — схема.
- `MainHook.__call__` для рядка `"fp"` лишає `k/v` недоторканими (тест `fp_reference_row_is_same_regime_unquantized`
  для bf16 і legacy32: `torch.equal` рядка 0 з входом, рядок 1 змінюється).
- `Meter.logits` рахує fp32-логіти (LM head fp32 chunks), застосовує Gemma-2 `final_logit_softcapping=30`,
  повертає fp64; `log_softmax`/KL — fp64. `fp_prefill` перевіряє `GEN.prefill_logits` проти `_full_logits_b1`
  того самого `runner` і того самого режиму; bf16 prefill дав `0.0`.
- Змішування bf16/legacy32 softcap/logits у коді немає.

## 4. `legacy32` у `bits_da17.py` відтворює `bits_measure.py`

- `HFRunner.enter_legacy32` робить те саме, що `HFRunner.__init__(dtype="legacy32")`: upcast нелінійних
  параметрів (embedding/norms/biases) у fp32, та сама заміна `Linear.forward` на fp32-каст ваги, той самий
  `regime`. `exit_legacy32` повертає bf16 біт-у-біт (assert по всіх параметрах).
- CPU-тест на tiny Gemma-2: свіжий `legacy32` runner і `bf16` runner після `enter_legacy32` дають
  **однакові** hidden states (`maxdiff=0.0`) і **однаковий** `Meter.window` KL u16 (`maxdiff=0.0`);
  після `exit_legacy32` bf16 hidden states збігаються з початковими (`maxdiff=0.0`).
- Додатково на реальній навченій локальній моделі `Qwen2.5-0.5B` (CPU, без GPU):
  `bf16` guard `u16 ratio=0.9520`, `u8 ratio=0.9856`; `Meter.window` u16 KL: `bf16=1.331166628`,
  `enter_legacy32=1.398254632`, свіжий `legacy32=1.398254632` (точно збігається з switched-гілкою).
  Тобто механізм `enter_legacy32` справді відтворює `bits_measure.py`, і на звичайній навченій моделі
  запобіжник проходить.
- Gemma-2 sliding window / attention / dtype: tiny Gemma-2 з `sliding_window=16`, `layer_types` alternating,
  softcap 50/30 і seq 24 (довше за вікно) проходить `prefill_kl` і `no_double_quant` в fp32/bf16/legacy32
  (обидва transformers); `legacy32` і `bits_measure.py` використовують той самий `HFRunner`/`attention_forward`.

## 5. Чи може `0.40× / 1.73×` бути викидом на одному 64-токенному промпті?

- `guard_outlier_sweep.py` (та сама `gate_regime_bf16_vs_legacy32`, випадкова `Gemma2Config` з softcap 50/30,
  `sliding_window=16`, 4 шари, hidden 256, head_dim 64; 3 випадкові 64-токенні промпти на кожен масштаб
  embedding): при масштабі 1× усі ratio `0.97–1.03`; при **великих активаціях** (embedding ×10/×20/×50)
  та сама реалізація дає `u16 = 0.744, 0.626, 1.418, 1.549, 1.919` і `u8 = 1.089, 1.143` — тобто відношення
  легко виходить за `[0.75, 1.35]` в обидва боки **без будь-якої зміни коду**, лише від масштабу активацій.
  Таблиця: `GUARD_OUTLIER_SWEEP.md`.
- Крім того, сам legacy32-замір на тому самому 64-токенному промпті в попередньому запуску
  (`_colab_da17_a4fe01c1_trial/mem9b.log`, a4fe01c1) давав `mean_bits_measure=0.0027588`, тоді як поточний
  guard legacy32 (1cb5ff03, A100) — `0.0045225`; це різні середовища/карта, але показує, що сітка u<L>
  (розривний `round` по min–max групи) чутлива до дрібних fp32-відмінностей і може «стрибати» навіть у
  legacy32-гілці. У 9B 42 шари × 8 KV-голів × 64 токени × 256 вимірів дають величезну кількість значень на межі бінів.
- Висновок по п. 5: на синтетичних малих Gemma-2 і на реальній Qwen2.5-0.5B вади не видно; отримані
  відношення `0.40/1.73` не є доказом вади і цілком узгоджуються з числовою чутливістю bf16-режиму на великій
  навченій Gemma-2-9B (великі активації/викиди + розривна сітка), але без картки/ваг 9B це не можна
  підтвердити остаточно.

## Підсумок

- Вади в коді `scripts/bits_da17.py` + `python/tenzo/kv/*` не знайдено: усі 5 пунктів перевірки пройдено;
  жодного патчу не застосовано; межі й визначення гейта (`64 токени, перший промпт, [0.75, 1.35]`) не змінювалися.
- За планом (§21/лист core 09:23): «Вади немає → напиши прямо, тоді D-A17 «не виміряно»».
  **D-A17 = «не виміряно»** з причиною:
  «у режимі bf16 стиснення кешу на gemma-2-9b-it дає KL, відмінну від legacy32 (u16 0.40×, u8 1.73×);
  legacy32 для генерації коштує ≈ 172 units, а межа 35».
- Якщо core захоче все ж відкрити bf16-режим, потрібна нова поправка до плану/меж (не наша компетенція);
  для остаточного підтвердження причини на 9B потрібен запуск на A100 (cloud) з діагностичними логами
  токенів/типів квантизатора — з нашої сторони лише CPU-діагностика.

## Файли

- `results/2026-12-25_ds/da17/diagnose_guard.py` — 13/13 PASS (tf 4.57.6 і 5.14.1).
- `results/2026-12-25_ds/da17/DIAGNOSE_GUARD.md` — вивід `diagnose_guard.py`.
- `results/2026-12-25_ds/da17/guard_outlier_sweep.py` + `GUARD_OUTLIER_SWEEP.md` — sweep embedding ×.
- `scripts/bits_da17.py selftest`: 80/80 PASS (обидва середовища).
