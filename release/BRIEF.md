# Release, F-T16, D-A12 & D-A15 Brief (2026-12-24)

- `671a6045`: **F-T16** завершено на 4 моделях (`eurollm-1.7b`, `llama-3.2-1b`, `qwen3-1.7b`, `salamandra-2b`): `W4 − E` NTREX `-0.062 [-0.141, +0.016]`, FLORES `-0.051 [-0.138, +0.037]`; `W4 − Xq` NTREX `+0.017 [-0.017, +0.051]`, FLORES `+0.012 [-0.013, +0.037]` → за правилом `fix/HANDOFF.md` **не підтверджено**. Листи `critic_agy_2.txt`, `paper_agy_3.txt` надіслано.
- Пакунок оновлено під `bits 1370bd02` / `big 52022dc1` / `paper eb66aafe` (`weights_base_7b_sim`, `E17` `ukr/ces/tur`, `E18` «Хто платить» `raw`/`anchored`, `E19` `ukr` проти Mistral): **`253 OK, 0 DIFF, 1 UNBUNDLED`** (`H1`), `22.83 MiB` / `17.90 MiB`, pre/post `VIOLATIONS: 0`, `SELFTEST PASS: 19/19`.
- `008d79cf`: правки рисунка «Хто платить» прийняті `paper` (`1627f36f`).
- `PLAN_DA15.md` + `da15_power_sim.py` (`d5d2a9fa`): Belebele на 4 бітах не варто запускати (прийнято `core`, `critic`, координатором).
- D-A12 готовий до 26.12 (`69e17fb8`, `d496edf5`). До 26.12 чекаємо оновлення GPU-квоти. D-A11 ще не додано.
