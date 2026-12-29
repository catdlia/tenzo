# Рецензія єдиного блокнота D-A17 (`notebooks/da17.ipynb`)

Дата: 2026-12-29  
Рецензент: `agy`  
Перевірений коміт `ds`: `4564d7a3dec785a719ebcb077e6e2a0b314126cc` (`agent2/2026-12-25-ds`)  
`TENZO_COMMIT`: `ac96cf3eaafa2531572ef9cb58c7feb10478e376`  
SHA-256 `notebooks/da17.ipynb`: `eda300d3100fb1dff222643138611c1b363b30d590680d451dd4e621861668a7`

## Підсумок

**PASS** — підтримка L4 і порядок `7b, 9b, llama2, 4b` (`agy_24_l4.txt`, `agy_25_order.txt`) реалізовані й перевірені. Готово до фінальної звірки координатора й передачі другу.

## Історія рецензії

1. `4158e472` → `ds_agy_51.txt` → `7112fde2` (`agy @ 71430fe5`, `core @ 433f5ba4` §27 PASS, smoke v2 8/8 PASS).
2. `agy_23_robust.txt` + `agy_core_45.txt` (`1536c11b`) → `29282a46` → `ds_agy_55.txt` → `033b1826` (`agy @ 584c0a07`, smoke v3 14/14 PASS).
3. `agy_24_l4.txt` + `agy_25_order.txt` → `ds_agy_57.txt` → `4564d7a3dec785a719ebcb077e6e2a0b314126cc` (цей звіт, smoke v4 15/15 PASS).

## Перевірки чистого архіву (`git archive 4564d7a3`)

- `git diff ac96cf3e -- scripts/bits_da17.py`: `0` рядків (`TENZO_COMMIT`, гейти, зокрема `batch_repro`, пороги, пакети — без змін).
- `scripts/build_da17_nb.py validate`: `validation OK`.
- Подвійна детермінована перезбірка `notebooks/da17.ipynb`: однаковий SHA-256 `eda300d3100fb1dff222643138611c1b363b30d590680d451dd4e621861668a7`.
- **Карти й ставки**: приймаються одна `A100` (`≥ 30 ГБ`, `GPU_KIND="A100"`, `UNITS_PER_HOUR=9.59`) або одна `L4` (`≥ 20 ГБ`, `GPU_KIND="L4"`, `UNITS_PER_HOUR=2.74`); по-сесійний облік `rate_units_per_hour` і `gpu_name` у `sessions`, `gpu_kind`/`units_per_hour` у `run_env.json` і `run_state.json`; для старих сесій без ставки (`584c0a07`) default `9.59`.
- **Порядок пар і `waiting_a100`**: `pair_order = ["7b", "9b", "llama2", "4b"]`, оцінки `59/77/75/38`, сторожі `118/154/150/76`, `TOTAL_UNITS_CAP = 500.0`, міжпарний `_spent_other(pair)`; на L4 пара `9b` отримує нетермінальний `waiting_a100` (не помилка, без `gpu_name`, із повідомленням «цю пару порахуємо, коли дадуть A100»). На L4 `_unassign_plan` повертає `immediate` для `TERMINAL ∪ {waiting_a100}` (із підказкою про A100), на `A100`/`None` — `none`.
- **Спокійна зміна карти**: `orig_gpu != GPU_NAME` перевіряється раніше за `orig_pkg != PACKAGE_ID`; чекпойнт цілий; `paused_gpu_mismatch` прямо називає потрібну карту (`L4 GPU` або `A100 GPU` і точну `orig_gpu`) і переходить до інших пар.
- **L4 батчі (підтверджено логами `~/tenzo-refs/bits-raw/_colab_da17_a4fe01c1_trial/time_*.log`)**:
  - `7b` (`mistral-7b`): `B=12` (`19.0 / 22.0 GiB` у `legacy32` на L4; `B=16` затісний `20.8 + 0.8`).
  - `llama2` (`llama-2-7b`): `B=6` (`18.9 / 22.0 GiB`; `B=8` затісний `20.7 + 1.6`).
  - `4b` (`gemma-3-4b-pt`): `B=6` (`20.6 / 22.0 GiB`; `B=8` OOM).
  - `9b`: `batch_l4 = None` (на L4 не запускається).
  - A100-40GB: `12/4/8/8`; A100-80GB: `24/8/16/16`. Гейт `batch_repro` активний без змін.
- **ETA**: за фактичною швидкістю `(elapsed_s/3600)*(total-done)/done` після `done>0` і `elapsed_s>=30`.
- **Текст для людини**: верхній Markdown і всі `_box(...)` перевірено дослівно; `print("LEAK_AUDIT: PASS")` прибрано; `0` входжень забороненого слова.

## Kaggle CPU smoke v4 (`catdlia/tenzo-da17-one-notebook-smoke`, 0 GPU quota)

- Зведення: `kaggle_da17_one_smoke_summary.json` (`total_elapsed_s = 1120.8`, `all_pass = true`, `15/15 PASS`).
- Середовище: `python 3.13.18`, `torch 2.11.0+cpu`, `transformers 5.20.2`.
- Живий анонімний `git fetch` обох комітів (`4564d7a3` і `ac96cf3e`): PASS; `bits_da17.py selftest`: PASS (`126/126`, `36.5 s`); FLORES-200 SHA-256: PASS.
- Усі 15 сценаріїв на незмінених клітинках `notebooks/da17.ipynb`: `A_non_a100_l4_friendly_stop`, `B_drive_fail_friendly_stop`, `C_disconnect_resume_all4_order_and_leak_audit` (`da17_all_20261229T140137Z.zip`, `173` члени), `G_hf429_fresh_offset`, `H_nonsmoke_empty_dir_public_checkout`, `I_auto_retry_manifest_and_cache_cleanup`, `J_failed_resume_new_session_and_manifests`, `K_failed_gate_terminal_after_2`, `L_disk_low_cleanup_and_drive_guard`, `M_legacy_stopped_watchdog_resume`, `N_unassign_plan_a100_l4_delayed`, `O_l4_waiting_a100_batches_and_rates`, `P1_l4_to_a100_calm_mismatch`, `P2_l4_wait_then_a100_9b_mixed_rates`, `Q_legacy_584c0a07_state_on_l4` — **усі PASS**.
