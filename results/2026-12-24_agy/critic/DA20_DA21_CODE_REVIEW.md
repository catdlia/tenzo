# Рецензія коду D-A20 і D-A21 (`9dc48dd6`, `395c2a39`, `agent2/2026-12-25-ds`)

**Дата:** 26.12.2026  
**Файли:** `scripts/bits_da20.py`, `scripts/bits_da21.py`, правки `scripts/bits_da16.py`, `results/2026-12-22_support/wmt24pp/ids/wmt24pp_krikri_*.ids`, `results/2026-12-25_ds/da21/tokenizer_parity.json`  
**Локальні selftest (із чистого `git archive 9dc48dd6`):**
- `python3 scripts/bits_da20.py selftest`: **`PASS (13/13 checks)`**
- `python3 scripts/bits_da21.py selftest`: **`PASS (8/8 checks)`**
- `python3 scripts/bits_da16.py selftest`: **`PASS (25/25 checks)`**

---

## 1. D-A20 (`scripts/bits_da20.py`): **`НЕ ЗАПУСКАТИ`** до 10-рядкового фіксу + конфігів Kaggle

### Блокуюча вада
- **`bits_da20.py` (р. 196–197) — мертва заглушка замість перевірки `sha256`:**
  ```python
  if not fp.exists() or fn not in gm.get("files", {}):
      reasons.append(f"missing committed krikri WMT ids {fn}")
  elif D16.nll_corpus is None:  # pragma: no cover
      pass
  ```
  Реальний `sha256` файлів `wmt24pp_krikri_*.ids` (і `ntrex_krikri_*.ids`) проти `ids_meta.json` **ніколи не перевіряється**. Потрібно замінити на реальну перевірку `sha256` (аналогічно до `bits_da21.py::check_ids`) і додати тест зіпсованого `sha256` у `selftest`.
- **Відсутні Kaggle `T4×2` job-конфіги** (`notebooks/kaggle_jobs/bits_da20_*.json`): проба `Krikri` (`--rows 2`, `--rows 5`) і 3 моделі з `--split --extra ""`.

### Перевірено й коректно
- Правило `4def9333` реалізовано точно: «не повторено» перевіряється першим за `hi(mean_per_token) < 0.12`; «повторено» iff `lo(PL per_token) > 0` І `lo(EL same_text) > 0` І `lo(EL per_token) > 0`.
- Гейти `split=True`, `legacy32`, два `gpu_names`, `peak_memory_allocated` на `cuda:0`/`cuda:1`, `peak_memory_target_window`, `PLLuM == Llama-3.1` по токенах, NLL на WMT24++, gate-first без чисел при провалі.
- **Незалежно перевірено `wmt24pp_krikri_pol.ids`:** `eng` побайтово збігається з `wmt24pp_llama3_eng.ids`; `pol` відрізняється рівно в одному вікні (вікно 29: **`377` проти `375` токенів**, на позиції 181 токен `127232` розбито на `294, 1604, 9509`, декодований текст однаковий). Це чесна властивість токенізатора `Krikri`, яку слід зафіксувати в `PLAN.md` до старту (за §23).

---

## 2. D-A21 (`scripts/bits_da21.py` + `395c2a39`): **`ЗГОДЕН ІЗ 2 ДРІБНИМИ ПРАВКАМИ`**

### Перевірено й коректно
- `tokenizer_parity.json` (18 файлів, 9 NTREX + 9 WMT24++): усі три токенізатори (`Base`, `DE`, `FR`) дають побайтово однакові `qwen_nobos` ids (`en-fr_FR.jsonl` @`fd7405c0`, NTREX `fra_Latn`).
- Перехресний гейт NLL на WMT24++ (`NLL(DE, deu) < NLL(FR, deu)` і `NLL(FR, fra) < NLL(DE, fra)`), `NLL/Base` описово.
- Правило §24 на токен («не повторено» першим), плацебо лише з 6 невчених неанглійських мов (`ukr, pol, ces, bul, tur, ell`, без `eng`), мітка `CoT-SFT, ~10B tokens`.

### 2 дрібні правки (разом із фіксом D-A20)
1. У `measure_cmd` передавати `peak_target=longest_qwen_wmt()` (зараз `None`).
2. У `selftest` додати тести провалу перехресного NLL-гейту та перевірки відсутності `eng` у плацебо.
