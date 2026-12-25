# Рецензія коду D-A17 у режимі `bf16` (`951a9569`, `agent2/2026-12-25-ds`)

**Дата:** 26.12.2026  
**Файли:** `python/tenzo/kv/runners.py`, `scripts/bits_da17.py`, `results/2026-12-25_ds/da17/{REVIEW_NOTES.md,bf16_bench.txt}`  
**План:** `PLAN.md` §21/§23 + поправка `02508b65`, `DA17_BF16_REVIEW.md` (`7ed35b91`)  
**Локальний selftest:** `PYTHONPATH=/tmp/opencode/pylibs python3 scripts/bits_da17.py selftest` (із чистого `git archive 9dc48dd6`) — **`PASS (80/80 checks)`**.

## Вердикт: **`ЗГОДЕН` на запуск D-A17 (`951a9569`) у `bf16`.**

---

## Перевірені умови (`DA17_BF16_REVIEW.md`)
1. **`B=1` prefill-еталон:** `gate_prefill_kl` порівнює `B=1 MainHook([scheme])` проти `B=1 QuantizedKVCache` (з тестом-шпигуном `batches=[1]`, `max=0.00e+00`); окремо додано `gate_prefill_fp` (`B=1`, `max=0.00e+00`).
2. **Режим `HFRunner(dtype="bf16")`:** перевіряє `all(p.dtype == torch.bfloat16)`, не викликає `_upcast_non_linear` і `_install_fp32_linear_cast`, зберігає `disable_tf32()`, квантизатор рахує у `fp32` і повертає `bf16`, `logits`/softmax/KL у `fp32`/`fp64`.
3. **Обернене перемикання `enter_legacy32()` / `exit_legacy32()` і запобіжник `regime_check`:** параметри чисто повертаються в `torch.bfloat16` (`assert`). На всіх 4 архітектурах (`Llama`, `Mistral`, `Gemma2`, `Gemma3`) `bf16_vs_legacy32_ratio` у `[0.906, 1.109]` (межі `[0.75, 1.35]`). Усі гейти (`fp_prefill`, `prefill_kl_u16/u8`, `no_double_quant_u16/u8`, `fp_parity`, `batch_repro`, `regime_check`) і однаковість `regime` перевіряються в `check_probe_gates` та `analyze_main`.
4. **Дефолт `--regime bf16`**; `legacy32` у `scripts/bits_measure.py` не змінено.

---

## Неблокуючі зауваження
1. **Перший GPU-прогін `gemma-2-9b-it`:** діагноз `B=2` vs `B=1` (перекидання бінів у сітці `u<L>`) теоретично переконливий, але на CPU обидва шляхи й раніше давали `0.0`. На першому реальному запуску `gemma-2-9b-it` на L4/A100 (`transformers 5.14.1`) обов'язково пересвідчитися, що проходять `fp_prefill` (`< 1e-5`), `prefill_kl_u16/u8` (`B=1`, `< 1e-5`) і `regime_check` (`0.75–1.35`). Якщо `B=1` усе ще розходиться — стоп і перевірка `use_cache=True` / `DynamicCache`.
2. **Опційне прискорення:** у `python/tenzo/kv/generate.py` ще рахується `runner.logits(out.last_hidden_state)` на всіх `T` токенах промпта (замість `[:, -1:, :]`); можна додати окремо без зміни математики.
