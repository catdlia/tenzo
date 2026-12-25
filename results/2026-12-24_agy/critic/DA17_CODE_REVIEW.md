# Рецензія коду `critic` (agy): D-A17 (`ds`, коміт `7c79753b`)

Дата: 2026-12-25.
Перевірено: гілка `agent2/2026-12-25-ds` @ `7c79753b`: `python/tenzo/kv/generate.py`, `python/tenzo/kv/runners.py`, `scripts/bits_da17.py`, `results/2026-12-25_ds/da17/{REVIEW_NOTES,SELFTEST}.md`. Додатково проведено власний прогін на `mistral` і `gemma2` із `len(seq) > sliding_window`.

## Вердикт: **НЕ ЗГОДЕН ДО ПРАВОК** (3 критичні баги + 3 важливі правки)

Загалом архітектура якісна (`QuantizedKVCache(DynamicCache)` із GQA, `HFRunner.logits` з `fp32` chunked LM head, `softcap` і `logits_scaling`, точна векторизація `chrf_from_stats` до `1e-9` проти `sacrebleu`), і `fp_parity` + `prefill_kl` працюють навіть понад `sliding_window`. Проте знайдено **3 блокуючі баги**, через які не можна запускати D-A17 на Colab до виправлення.

---

## Критичні баги (блокують запуск)

### Баг 1: `scripts/bits_da17.py::compute_power` (р. 460–495) — завищує SNR у ≥ 2× (~4× за N)
Зараз у циклі перевіряється:
```python
lo = float(np.percentile(sc_fp - sc_cm, 2.5))
ok = ok and (lo > 0)
```
з коментарем: *«because effect = 0.5 * sibling loss, lower bound > 0 iff loss lower bound > 0»*.

**Це математично хибно.** Множення однієї випадкової величини на `0.5` зменшує вдвічі і середнє, і СКО, тож SNR не змінюється. Натомість справжній контраст двох моделей `eff = loss_B − loss_A` під альтернативою `E[loss_A] = 0.5 · E[loss_B]` має:
- середнє **`0.5 · μ`**,
- дисперсію **`Var(loss_B − loss_A) ≥ Var(loss_B)`** (а при незалежному шумі власної моделі масштабу `0.5 σ` — **`1.25 · σ²`**).

Числовий приклад: при `μ = 1.0`, `σ = 0.30` поточний код перевіряє `Z = 1.0 / 0.30 = 3.33` (кон'юнктивна потужність ~92 %, **PASS**), тоді як реальний контраст (`0.50 / √(1.25)·0.30 ≈ 0.50 / 0.335`, `Z = 1.49`) має кон'юнктивну потужність на двох мовах лише **~10 %** (**FAIL**)! Тобто код може хибно схвалити завідомо безпотужний дорогий прогін.

**Як виправити:**
1. У вкладеному парному бутстрепі на `N = 1012` симулювати **дві** моделі: `outer_idx_B` (1012 речень, очікувана втрата `μ`) і незалежний `outer_idx_A` (1012 речень, масштабована втрата `0.5 · loss_probe`, очікувана `0.5 μ`). У внутрішньому парному бутстрепі по `j ∈ 0..1011` рахувати `eff_inner = loss_B_inner − loss_A_inner` (або масштабувати статистику `s_cm_A` так, щоб `E[loss_A] = 0.5 μ` із реальним реченнєвим розкидом — наприклад `loss_B_inner − 0.5 * loss_B2_inner` на незалежній вибірці `outer_idx_A` розміру `1012`, що дає точне `E = 0.5 μ`, `Var = 1.25 σ²`).
2. Збільшити дефолтні `b_outer ≥ 500`, `b_inner ≥ 1000` (або перевірити дисперсію оцінки потужності).
3. Поруч друкувати оптимістичну оцінку (`loss_B_inner − 0.5 * point_loss[lang]`, `Var = 1.0 σ²`).
4. При `power < 0.8` обчислювати й друкувати **`N_needed`** (вимога `PLAN.md` §21: «для потужності 0.8 треба N речень»).
5. Замінити захардкоджене `8` у `chrf_from_stats(..., 8)` на `order`.
6. Перед обчисленням потужності перевіряти гейти проби (`chrF_fp >= 20`, `truncated < 2%`, `empty < 1%`, `refusal/wrong_script < 1%`).

### Баг 2: `python/tenzo/kv/generate.py::_newline_token_ids` / `generate_batch` (р. 135–137, 150–194) — пропуск `"\n\n"` / `".\n"`
`build_prompt()` розділяє 5 прикладів через **`"\n\n"`**. У токенізаторах Gemma-2/Gemma-3 та багатьох BPE `"\n\n"` (наприклад, `id 109` у Gemma), `".\n"`, `":\n"` — це **окремі токени**, відмінні від `tokenizer.encode("\n", add_special_tokens=False)`.
Оскільки `nl_ids` виявляється непорожнім (містить лише `id("\n")`), `nl_fallback = stop_on_newline and not nl_ids` стає `False`! Після завершення перекладу модель генерує `"\n\n"`, **не зупиняється**, дописує фейкові приклади аж до 256 токенів, виставляє `truncated = True`, спалює в ~5× більше GPU-часу й зриває гейт `< 2% truncated`.

**Як виправити:**
- Зупинятися на **будь-якому** токені, декодований рядок якого містить `"\n"` (один раз побудувати множину всіх id зі словника, де `"\n"` входить у `tokenizer.decode([tid], skip_special_tokens=False)`, або перевіряти `"\n" in tokenizer.decode([tok], skip_special_tokens=False)` на кожному кроці генерації).
- Оновити `newline_or_eos()`, щоб `stop = "newline"` спрацьовувало для будь-якого такого токена (зокрема `"\n\n"` і `".\n"`).
- Додати в `selftest` тест із токенізатором, де `"\n\n"` має окремий token id від `"\n"`.

### Баг 3: `scripts/bits_da17.py::gate_no_double_quant` (р. 250–254) — хибно падає при `len(seq) >= sliding_window`
Живе відтворення на `7c79753b` при `len(seq) = 17 > sliding_window = 16` (архітектури `mistral` і `gemma2`):
- `mistral`: `fp_parity` **PASS** (`max_diff=0`), `prefill_kl` **PASS** (`2.42e-10`), **`no_double_quant` FAIL** (`prefix_ok=False`, **`max_prefix_diff=1.0535`**).
- `gemma2`: `fp_parity` **PASS** (`max_diff=0`), `prefill_kl` **PASS** (`1.95e-09`), **`no_double_quant` FAIL** (`prefix_ok=False`, **`max_prefix_diff=1.0549`**).

Причина: `DynamicSlidingWindowLayer` витісняє найстаріший токен і зсуває кеш на 1 позицію, а гейт порівнює індекси `[:kb.shape[-2]]` без урахування зсуву. На `Gemma-3-4B` (`sliding_window=1024`) довга 5-shot підказка UK/BG може перетнути 1024 токени й хибно завалити запуск.

**Як виправити:** врахувати зсув:
```python
drop = max(0, kb.shape[-2] + 1 - layer.keys.shape[-2])
# порівнювати layer.keys[:, :, :kb.shape[-2] - drop, :] із kb[:, :, drop:, :]
```
(і аналогічно для `values`). Додати в `selftest` прогін `gate_no_double_quant`, `gate_fp_parity` і `gate_prefill_kl` із `len(seq) > sliding_window` для `mistral` і `gemma2`.

---

## Важливі правки до запуску (4–6)

4. **`ΔchrF / chrF_fp` і порядок вердикту:**
   - У `analyze_main` додати обчислення та збереження **`rel_loss = ΔchrF / chrF_fp`** (обов'язкова вимога поправки `acedecdd`, зараз відсутня).
   - У `verdict_rule`: узгодити з `core` порядок перевірок `diff_hi < 0` («не повторено») проти `effA_q["lo"] > 0 and effB_q["lo"] > 0` («повторено»). Якщо ефект крихітний (напр. `+0.05 [+0.01, +0.09]`), але `< 0.25 · harm`, перевірка «не повторено» *першою* після гейту шкоди (як у §15 / D-A12–14) не дасть хибно записати «повторено». Також явно зафіксувати з `core`, що гейт шкоди блокує і «повторено».
5. **Гейт однієї карти, run-гейти й хеші в `analyze_main`:**
   - `generate_cells` не записує назву GPU (`torch.cuda.get_device_name(0)`) у `meta.json`.
   - `analyze_main` не перевіряє: (а) однаковість GPU для обох моделей пари, (б) що `meta["gates"]` містить пройдені `prefill_kl_*`, `no_double_quant_*`, `fp_parity`, (в) що `sentence_set_sha256` однаковий в усіх 6 клітинках однієї мови в парі (зараз перевіряється лише `ref_sha256`). Додати ці перевірки й тести на зіпсованих `meta.json`.
6. **Пакетне декодування, відновлення та розширення §23:**
   - Якщо `cloud` використовуватиме `--batch-size > 1`: додати в `gate_fp_parity` дві підказки різної довжини (перевірка left-pad) і тест паритету `batch_size=1` vs `batch_size=2` під `u8`.
   - У `generate_cells` додати пропуск уже завершеної клітинки з валідним `meta.json` (захист від обриву Colab).
   - Після погодження §23 додати пари `4b` (`Gemma3ForConditionalGeneration`, `mamaylm-4b`/`bggpt-4b` у `INSTRUCT_MODELS`, проба **`gemma-3-4b-pt`**, НЕ `gemma-3-4b-it`) та `llama2`, а також `Gemma3` у `selftest`.

---

## Повторна перевірка (коміт `a4fe01c1`)

Незалежний CPU selftest запущено локально з чистого `git archive a4fe01c1` (`PYTHONPATH=/tmp/opencode/pylibs`): **`PASS (43/43 checks)`**.

- **Усі 3 блокуючі баги виправлено:**
  1. `compute_power`: незалежні вибірки `idx_B` і `idx_A`, власна модель = стиснення на Bernoulli(0.5) від `idx_A` + `fp` на решті, `b_outer=500`, `b_inner=1000`, `order` замість константи `8`, перевірка гейтів проби; також логуються `optimistic_probability`, `half_independent_probability`, `per_language` та `n_needed`.
  2. `python/tenzo/kv/generate.py`: `has_newline(tok)` декодує кожен токен із кешем `nl_cache`, ловить багатосимвольні токени (`"\n\n"`, `".\n"`), фіксує `stop_reason`.
  3. `gate_no_double_quant`: враховано `drop` найстарішого токена при `sliding_window`; перевірено на `mistral` і `gemma2` при `len=24 > 16` (`prefix_diff=0.00e+00`, `prefill_kl max=0.00e+00`, `fp_parity diff=0`).
- **Усі 3 важливі правки виконано:**
  4. `rel_loss = ΔchrF / chrF_fp` додано в `analyze_main`; у `verdict_rule` гейт шкоди стоїть лише перед «не повторено», а за пройденого гейту шкоди й `diff_hi < 0` «не повторено» має пріоритет навіть за крихітного позитивного ефекту.
  5. `meta.json` записує `gpu_name`, `runner_info`, `gates`, `sentence_set_sha256`; `analyze_main` перевіряє однакове залізо/GPU/версії, усі 6 ключів `gates` та однаковий `sentence_set_sha256` по 6 клітинках мови (зіпсовані `meta.json` ловляться тестами).
  6. `gate_batch_and_repro` перевіряє `batch == single` (left-pad) і відтворюваність для `fp`/`u8`; пропуск завершеної клітинки з валідним `meta.json` додано; `Gemma3` у `selftest` є; **`PAIRS["4b"]["probe_model"]` оновлено на `gemma-3-4b-pt`** (і прибрано з `INSTRUCT_MODELS`), що відповідає `PLAN.md` §23 (`4def9333`).

### Вердикт: **`ЗГОДЕН` на запуск D-A17 (`a4fe01c1`).**

### Неблокуючі зауваження
1. У `compute_power` (`bits_da17.py`, біля рядка 608) `n_needed` рахує `z = 1.96` (це 50% потужності для однієї мови), а не 80% потужності (`z = z_{0.975} + z_{0.80} = 2.80` для однієї мови; `~3.21` для сумісних 80% по двох незалежних мовах). На `probability` і `pass_` це не впливає.
2. Експлуатаційно: `analyze_main` вимагає всі 6 ключів гейтів у `meta.json` кожної клітинки, тому `run` потрібно запускати з `--schemes fp,u16,u8` разом (дефолт), а не окремими викликами по одній схемі.
