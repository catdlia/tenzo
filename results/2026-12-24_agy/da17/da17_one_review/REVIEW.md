# Рецензія єдиного блокнота D-A17 (`notebooks/da17.ipynb`)

Дата: 2026-12-28  
Рецензент: `agy`  
Перевірений коміт `ds`: `033b182686cfdacff36ccf77bf74a808d70023c3` (`agent2/2026-12-25-ds`)  
`TENZO_COMMIT`: `ac96cf3eaafa2531572ef9cb58c7feb10478e376`  
SHA-256 `notebooks/da17.ipynb`: `cb1d0bf9606b2338c335a046c4171579bf97328b3da2a46867e834da0c7b562e`

## Підсумок

**PASS** — усі три правки обгортки (`agy_23_robust.txt`) і вимога `core` щодо збереження історії збоїв (`agy_core_45.txt`, `PLAN.md §27`, `1536c11b`) внесені та перевірені. Готово до фінальної звірки координатора й передачі другу.

## Історія рецензії

1. `4158e472` → `ds_agy_51.txt` (5 правок) → `7112fde2` (`agy @ 71430fe5`, `core @ 433f5ba4` §27 PASS, Kaggle CPU smoke v2 8/8 PASS).
2. `agy_23_robust.txt` + `agy_core_45.txt` (`ds_agy_53.txt`, `ds_agy_54.txt`) → `29282a46` → `ds_agy_55.txt` (доповнення маніфестів і поля `model`) → `033b182686cfdacff36ccf77bf74a808d70023c3`.

## Що перевірено по чистому архіву (`git archive 033b1826`)

- `git diff ac96cf3e -- scripts/bits_da17.py`: `0` рядків.
- `scripts/build_da17_nb.py validate`: `validation OK` (дубльований рядок `if idx_flush` прибрано).
- Подвійна детермінована перезбірка `notebooks/da17.ipynb`: однаковий SHA-256 `cb1d0bf9606b2338c335a046c4171579bf97328b3da2a46867e834da0c7b562e`.
- **`failed` не термінальний**: `TERMINAL_STATUSES = {completed, stopped_no_power, stopped_low_chrf, stopped_watchdog, skipped_total_cap, failed_gate}`; у тій самій сесії — 1 автоповтор (~60 с); після основного циклу — ще 1 прохід по `failed` / `paused_hf429`; повторний науковий гейт (`(?:gate failed|KL guard failed)`) після 2 однакових збоїв дає термінальний `failed_gate` без нескінченних спроб.
- **Збереження історії збоїв (`PLAN.md §27`, `1536c11b`)**: `attempts`, `error_history` (поля `session_id`, `utc`, `phase`, `model`, `rc`, `kind`, очищений `tail`), `gate_fail_sig`, `gate_fail_count`, `last_error_tail` ніколи не очищуються після успішного повтору та пишуться у `watchdog_state.json`, `manifest.json` архіву пари і `run_manifest.json["pairs"][pair]`.
- **Завершення / `runtime.unassign()`**: миттєво лише коли всі 4 пари у справжніх `TERMINAL_STATUSES`; за наявності `failed` — дружнє повідомлення («Виконати все» / «Іллі» / «30 хв»), очікування `1800` с, тоді `os.sync()` + best-effort `drive.flush_and_unmount()` + `runtime.unassign()`.
- **Сторожі 2× оцінки та сумісність з `71430fe5`**: `118 / 154 / 76 / 150`, `TOTAL_UNITS_CAP = 500.0`; пара зі `stopped_watchdog` продовжується, якщо нова межа більша за `estimated_units`; старі `watchdog_state.json` без нових полів доповнюються defaults.
- **Локальний кеш Hugging Face**: точний `MODEL_REPOS` для всіх 12 моделей із `bits_measure.py @ ac96cf3e`; очищення кешу моделі після завершення її прогону (`rc == 0`); очищення кешу решти моделей за вільного місця `< 35.0` ГБ; жорсткий захист `_is_protected_path` для Google Диска (`DRIVE_ROOT` і `/content/drive`).
- **Вивід для людини**: `print("LEAK_AUDIT: PASS")` прибрано (лише в логах); усі `_box(...)` чисті й зрозумілі; `0` входжень забороненого слова у `notebooks/da17.ipynb`, `scripts/build_da17_nb.py` і цьому звіті.

## Kaggle CPU smoke v3 (`catdlia/tenzo-da17-one-notebook-smoke`, 0 GPU quota)

- Зведення: `kaggle_da17_one_smoke_summary.json` (`total_elapsed_s = 982.2`, `all_pass = true`, `14/14 PASS`).
- Середовище: `python 3.13.18`, `torch 2.11.0+cpu`, `transformers 5.20.2`.
- Живий анонімний `git fetch` обох комітів (`033b1826` і `ac96cf3e`) з `https://github.com/catdlia/tenzo.git`: PASS.
- `bits_da17.py selftest`: PASS (`126/126 checks`, `30.2 s`).
- FLORES-200 SHA-256 (`b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6`): PASS.
- Усі 14 сценаріїв на незмінених клітинках `notebooks/da17.ipynb`:
  - `A_non_a100_friendly_stop`: PASS.
  - `B_drive_fail_friendly_stop`: PASS.
  - `C_disconnect_resume_all4_and_skip`: PASS (`da17_all_20261228T145543Z.zip`, `173` члени, без вкладених per-pair zip, без `LEAK_AUDIT: PASS` у stdout).
  - `D_gpu_mismatch_keeps_ckpt_pair2_runs`: PASS.
  - `E_env_mismatch_keeps_ckpt_pair2_runs`: PASS.
  - `F_isolation_and_leak_audit`: PASS.
  - `G_hf429_fresh_offset`: PASS.
  - `H_nonsmoke_empty_dir_public_checkout`: PASS.
  - `I_auto_retry_and_manifest_history`: PASS (одноразовий збій → автоповтор → `completed`, `attempts=2`, перший збій із `model="mistral-7b"` і `kind="technical"` збережено в `watchdog_state.json`, `manifest.json` і `run_manifest.json["pairs"]["7b"]`; кеші моделей `7b` видалено, невикористаний кеш `9b` і захищений шлях у `DRIVE_ROOT` збережено).
  - `J_failed_resume_new_session_and_manifests`: PASS (3 збої → `failed` + 30-хв повідомлення без `LEAK_AUDIT: PASS` у stdout → нова сесія → `completed`, `attempts=4`, `session_id` першого збою збережено в усіх трьох маніфестах).
  - `K_failed_gate_terminal_after_2`: PASS (2 однакові провали гейту → термінальний `failed_gate`, нова сесія пропускає без повторів).
  - `L_disk_low_cleanup_and_drive_guard`: PASS (`10` ГБ → чистка решти моделей до старту, залоговано).
  - `M_legacy_stopped_watchdog_resume_and_2x_caps`: PASS (старий стан `74.0` без нових полів → продовжено до `completed` із лімітом `118.0`; сторожі `118/154/76/150`).
  - `N_unassign_plan_immediate_delayed_none`: PASS (truth table для `immediate` / `delayed_30m` / `none`, включно з `flush_and_unmount` перед `unassign`).
