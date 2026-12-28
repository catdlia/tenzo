# Рецензія єдиного блокнота D-A17 (`notebooks/da17.ipynb`)

Дата: 2026-12-28  
Рецензент: `agy`  
Перевірений коміт `ds`: `7112fde2f622aef93a0322fd752d707b2653e1c8` (`agent2/2026-12-25-ds`)  
`TENZO_COMMIT`: `ac96cf3eaafa2531572ef9cb58c7feb10478e376`  
SHA-256 `notebooks/da17.ipynb`: `b2e02539a614f1491fb857069413d12ba31daad7f58ee87fbd7cd08ad8c28a49`

## Підсумок

**PASS** — готово до швидкої звірки `core` за §27 і передачі другу.

## Історія рецензії

1. Початковий коміт `4158e472`: виявлено 5 правок (перевірка `bits_da17.py` до `git checkout` у non-smoke `CELL1`; перезапис `package_id`/`TENZO_COMMIT` до перевірки при продовженні; читання старого `429` у `_hf429`; видалення старих zip до `_write_zip_atomic`, подвійне пакування per-pair zip у `da17_all_*.zip`, відсутність `fsync`/`os.sync`/`drive.flush_and_unmount`; формулювання опису, ETA, гігієна таймера, точна перевірка 18 клітинок і UX-повідомлення).
2. Коміт `7112fde2f622aef93a0322fd752d707b2653e1c8`: усі 5 правок внесено й перевірено за чистим архівом (`git archive`).

## Перевірки чистого архіву (`7112fde2`)

- `git diff ac96cf3e -- scripts/bits_da17.py`: `0` рядків.
- `scripts/build_da17_nb.py validate`: `validation OK`.
- Подвійна детермінована перезбірка `notebooks/da17.ipynb`: однаковий SHA-256 `b2e02539a614f1491fb857069413d12ba31daad7f58ee87fbd7cd08ad8c28a49`.
- Старі файли `notebooks/da17_friends_legacy32.ipynb` і `notebooks/DA17_FRIENDS_GUIDE_UK.md` прибрано.
- Верхня Markdown-клітинка й усі `_box(...)` повідомлення прочитані дослівно очима людини, яка вперше бачить Colab: 1 коротке речення, 4 нумеровані кроки, 1 рядок про обрив/продовження, ~26 год на A100 і папка `tenzo_da17` на Диску; без внутрішніх слагів, таблиць units, сторожів, ліцензій, `HF_TOKEN`, `SMOKE`, `sha` чи історії змін.
- Усі 3 code-клітинки згорнуті (`#@title`, `metadata.cellView="form"`), нуль ручних змінних, сторожі `74/96/47/94`, межа `320.0`, облік `session_wall_time` (`9.59` units/год).
- Перевірка термінології: `0` входжень забороненого слова в `notebooks/da17.ipynb`, `scripts/build_da17_nb.py` і цьому звіті.

## Kaggle CPU smoke v2 (`catdlia/tenzo-da17-one-notebook-smoke`, 0 GPU quota)

- Зведення: `kaggle_da17_one_smoke_summary.json` (`total_elapsed_s = 610.0`, `all_pass = true`).
- Середовище: `python 3.13.18`, `torch 2.11.0+cpu`, `transformers 5.20.2`.
- Живий анонімний `git fetch` обох комітів (`7112fde2` і `ac96cf3e`) з `https://github.com/catdlia/tenzo.git`: PASS.
- `bits_da17.py selftest`: PASS (`126/126 checks`, `30.9 s`).
- FLORES-200 SHA-256 (`b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6`): PASS.
- Сценарії на незмінених клітинках `notebooks/da17.ipynb`:
  - `A_non_a100_friendly_stop`: PASS.
  - `B_drive_fail_friendly_stop`: PASS.
  - `C_disconnect_resume_all4_and_skip`: PASS (обрив `exit 42`, порожня нова сесія, усі 4 пари `completed`, `da17_all_20261228T124401Z.zip` без вкладених per-pair zip, `172` члени, SHA-256 `run_manifest.json`, 4× «уже завершена, пропускаю.»).
  - `D_gpu_mismatch_keeps_ckpt_pair2_runs`: PASS.
  - `E_env_mismatch_keeps_ckpt_pair2_runs`: PASS.
  - `F_isolation_and_leak_audit`: PASS.
  - `G_unassign_truth_table_and_429_offset`: PASS (`flush_and_unmount` перед `unassign` лише за дозволеної комбінації; старий `429` не тригерить, новий тригерить).
  - `H_nonsmoke_empty_dir_public_checkout`: PASS (реальний `git checkout` у порожню теку до перевірки `bits_da17.py`).

## Неблокуюче косметичне зауваження

- У `scripts/build_da17_nb.py` (`validate_notebook`) рядок `if idx_flush < 0 or idx_flush > idx_unassign:` продубльований двічі. На роботу блокнота не впливає; перезбірка не потрібна.
