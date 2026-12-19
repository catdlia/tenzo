# E8 — Spectra: тернарні (`TriLM`) проти float (`FloatLM`) ваг у `tenzo.kv`

- **Гілка / worktree:** `agent2/2026-12-19-spectra` (від `claude/2026-12-18-kvlib@12f0f0b`), `~/CLionProjects/tenzo-spectra`.
- **Поточний стан:** Блок 0 (пре-реєстрація) — **виконано**; очікує запуску Kaggle T4 (`catdlia/tenzo-kv-spectra-e8`).

## Стан блоків

| Блок | Опис | Статус | Артефакти |
|---|---|---|---|
| **Блок 0** | Worktree, перевірка моделей Spectra, генерація `ids/`, [PLAN.md](PLAN.md), job JSON, `scripts/analyze_spectra_e8.py` | **DONE** | [PLAN.md](PLAN.md), [ids/meta.json](ids/meta.json), [spectra_e8.json](../../notebooks/kaggle_jobs/spectra_e8.json), [analyze_spectra_e8.py](../../scripts/analyze_spectra_e8.py) |
| **Блок 1** | Прогін Kaggle T4 (`12` задач: `3` пари × `{primary, replicate}`), синхронізація та аналіз | **PENDING** | — |

## Перевірка вхідних даних (Блок 0)

- **Пари моделей** (`SpectraSuite`, Apache-2.0, ungated, `LlamaForCausalLM`, `head_dim=64`, `bos_token_id=0`, спільний `tokenizer.json` blob `eb39a3d940ed41b696b46287f39ba3b76aad03f6`, `sha256: 870f4e2baa6b683221fa52004d5d6f40ab8c9d31961617304b78c910c2c3caf2`):
  - `560M`: `FloatLM_560M` vs `TriLM_560M_Unpacked` (`2.28 GB` fp32)
  - `1.5B`: `FloatLM_1.5B` vs `TriLM_1.5B_Unpacked` (`6.06 GB` fp32)
  - `2.4B`: `FloatLM_2.4B` vs `TriLM_2.4B_Unpacked` (`9.85 GB` fp32)
- **FLORES-32 EN/UK `.ids`:** згенеровано тим самим `encode_parallel_windows` з перевіркою `flores_windows_meta.json` `sha256_16` (без сирого тексту в репо).
  - `flores_spectra_en.ids`: `32` вікна, `5,833` токенів (макс. `217`), `sha256: c5f91b39ee4f55cb3cc16b068f530c69412db57aebd0057ea9b51b9113a90a1b`.
  - `flores_spectra_uk.ids`: `32` вікна, `17,447` токенів (макс. `597`), `sha256: 29d8d02de03cb11288d337b0a5827a1ee6dc0698afd90e1f99b4c022984c8f3d`.
  - Побайтово збігається з `agent2/2026-12-19-survey:results/2026-12-19_survey/ids/flores32_spectra_{en,uk}.ids`.
