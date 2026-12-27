# D-A17: режим `bf16_kv32` — CPU-перевірки, sweep, оцінка A100

## Що змінено

- `python/tenzo/kv/runners.py`: новий режим `HFRunner(dtype="bf16_kv32")`.
  - Усі параметри лишаються `torch.bfloat16` (assert).
  - `q_proj`, `k_proj`, `v_proj` на кожен виклик upcast-ять вхід/вагу/bias у fp32 і повертають fp32.
  - `rotary_emb` / `rotary_emb_local` повертають `cos/sin` у fp32 (працює і з 3-аргументним `layer_type` у transformers 5.x).
  - `o_proj` кастує fp32-вихід уваги до `weight.dtype` (bf16) перед `F.linear`.
  - `enter_legacy32()` / `exit_legacy32()` підтримують `bf16` і `bf16_kv32`: перемикають на повний legacy32
    (включно з `layer_major`) і повертають попередній режим біт-у-біт, усі параметри знову bf16.
  - Решта режимів (`legacy`, `legacy32`, `fp32`, `bf16`) не змінені.
- `scripts/bits_da17.py`:
  - `--regime bf16_kv32`; `gate_regime_bf16_vs_legacy32` (ті самі 64 токени, B=2 `Meter.window`, межі
    `[0.75, 1.35]` для u16/u8) приймає `bf16` і `bf16_kv32`; у `check_probe_gates` / `analyze_main` новий режим
    дозволено і вимагає `regime_check`.
  - `--device-map` (default `None`) передається в `HFRunner`.
  - `--gate-only`: після `fp_prefill`, `regime_check`, `prefill_kl_u16/u8`, `no_double_quant_u16/u8` пише
    `<out>/<split>/<model>/meta_gate.json`, друкує JSON гейтів і виходить до `fp_parity`/`batch_repro` і генерації.
  - У selftest додано 42 перевірки (80 → 122) для tiny Llama, Gemma-2 (sliding/full) і Gemma-3 (q_norm/k_norm,
    чергування sliding/full): dtype, dtype-шлях, fp_prefill, prefill_kl u16/u8, no_double_quant u16/u8, зіпсовані
    prefill/parity, fp_parity проти HF `model.generate`, batch/repro, ratio-guard, точні enter/exit legacy32 (0.0).
- `results/2026-12-25_ds/da17/recount_da17.py`, `verify_da17_gates.py`: приймають `bf16_kv32` і вимагають
  `regime_check` (правила/пороги не змінені).
- `guard_outlier_sweep.py` + `GUARD_OUTLIER_SWEEP.md`: sweep тепер порівнює `bf16` і `bf16_kv32` (обидва проти legacy32).
- `kv32_norm_diag.py` + `KV32_NORM_DIAG.{md,json}`: діагностика norms / fp32 input_layernorm.
- `qwen_local_guard.py` + `QWEN_LOCAL_GUARD.{md,json}`: локальний Qwen2.5-0.5B CPU.
- `estimate_a100_bf16_kv32.py` + `A100_BF16_KV32_ESTIMATE.{md,json}`: аналітична оцінка A100.

## Selftest

`PYTHONPATH=/tmp/opencode/pylibs python3 scripts/bits_da17.py selftest` (transformers 4.57.6):
**PASS (122/122 checks)**, exit 0 (`selftest_kv32_tf457.txt`).
`PYTHONPATH=/tmp/opencode/tf514:/tmp/opencode/pylibs python3 scripts/bits_da17.py selftest`
(transformers 5.14.1): **PASS (122/122 checks)**, exit 0 (`selftest_kv32_tf514.txt`).
Обидва логи — у цьому каталозі; `recount_da17.py selftest` 12/12, `verify_da17_gates.py selftest` 25/25.

## Guard sweep (synthetic Gemma-2, embedding × scale, 3 промпти)

| scale | bf16 u16 / u8 (поза) | bf16_kv32 u16 / u8 (поза) |
|---|---|---|
| 1 | 1.006,1.008,0.986 / 1.031,0.967,1.023 (0/3) | 1.045,1.008,1.069 / 1.001,0.979,1.021 (0/3) |
| 5 | 0.921,1.032,1.028 / 1.109,1.004,1.053 (0/3) | 0.947,1.123,1.093 / 1.201,1.120,1.134 (0/3) |
| 10 | 0.936,0.744,1.102 / 0.982,1.089,1.054 (1/3) | 1.075,1.038,1.221 / 1.100,1.209,0.976 (0/3) |
| 20 | 1.302,0.844,0.626 / 0.961,0.970,1.014 (1/3) | 1.116,1.078,0.763 / 0.945,1.047,0.895 (0/3) |
| 50 | 1.549,1.418,1.401 / 1.068,1.143,1.036 (3/3) | 1.499,1.411,1.426 / 1.126,1.160,1.065 (3/3) |

Дрейф на ×50 лишився в обох (лише u16; u8 у нормі). Окрема діагностика на ×10/20/50:
- `bf16_norms` (арифметика RMSNorm повністю bf16): ×10 0/3, ×20 **2/3** (u16 0.564, 1.419), ×50 3/3;
- `fp32_inln` (неокруглений fp32-вихід input_layernorm, ваги/MLP bf16): ×10 0/3, ×20 0/3, ×50 **3/3**
  (u16 1.549, 1.381, 1.380);
- основна специфікація лишається: ваги й MLP bf16, norms bf16 I/O; жоден із двох діагностичних варіантів
  не прибирає дрейф ×50.

## Локальний Qwen2.5-0.5B (CPU)

Послідовність: перші 64 токени першого ukr FLORES-200 dev промпта (5-shot), sha256 ids
`a468ad0cfd623e0c1d2145ed549ecdcc590485fa1be465f9926d1d37b9371b0d`.

| режим | u16 KL (режим / legacy32) | u16 ratio | u8 KL (режим / legacy32) | u8 ratio | ok |
|---|---|---|---|---|---|
| bf16 | 1.051265710 / 1.277081304 | 0.8232 | 4.904021689 / 2.986971423 | 1.6418 | False |
| bf16_kv32 | 1.305956450 / 1.277081304 | 1.0226 | 3.367496449 / 2.986971423 | 1.1274 | **True** |

`--gate-only` перевірено на цій же моделі (CPU, `--limit 4`, `PYTHONPATH=/tmp/opencode/pylibs`):
усі шість гейтів `ok=true` (`fp_prefill`, `regime_check` u16 1.0226 / u8 1.1274,
`prefill_kl_u16/u8`, `no_double_quant_u16/u8`), записано `meta_gate.json`, exit 0.

## Аналітична оцінка A100 (до кроку 1 на A100, не вимір)

Деталі: `A100_BF16_KV32_ESTIMATE.md`. База — виміряні L4 legacy32 `time_*.log`; 9b екстрапольовано з 7b
(вагове відношення трафіку 1.300; успішного time-логу 9b немає). Частки трафіку (qkv/o/mlp/head):
4b 9.2/4.6/68.9/17.3%, 7b 11.3/7.6/79.3/1.8%, 9b 13.3/6.7/70.1/9.9%, llama2 24.4/8.1/65.5/2.0%.
bf16-частка (o+mlp) 73.5/86.8/76.7/73.6%; fp32-частка (qkv+head) 26.5/13.2/23.3/26.4%.

| пара | ефективне прискорення (конс./центр./опт.) | A100 год (конс./центр./опт.) | A100 units (конс./центр./опт.) |
|---|---|---|---|
| 4b | 5.57 / 9.15 / 15.02× | 2.50 / 1.52 / 0.93 | 23.9 / 14.6 / 8.9 |
| 7b | 12.19 / 16.62 / 24.74× | 1.77 / 1.30 / 0.87 | 17.0 / 12.5 / 8.4 |
| 9b | 10.01 / 14.33 / 22.71× | 2.81 / 1.96 / 1.24 | 26.9 / 18.8 / 11.9 |
| llama2 | 7.82 / 11.79 / 18.20× | 3.52 / 2.33 / 1.51 | 33.7 / 22.4 / 14.5 |
| **Разом 4 пари** | — | **7.11 / 10.5 / 4.5 год** | **68.2 / 101.6 / 43.6 units** |

**Межа 35 units на всі 4 пари перевищується вже в центральній оцінці (68.2 units; 7.11 год A100) і навіть
в оптимістичній (43.6 units).** Навіть чотири проби окремо — центрально 22.4 units (14.3–33.3), основне — 45.8.
Це аналітична оцінка за формулою `T_A100 = T_L4 * [share_fp32/(s_pure/r) + share_bf16/s_pure]`
(`s_pure` — прискорення чистого bf16 на A100 проти L4 legacy32, `r` — відносне сповільнення fp32-частини),
з припущеннями: A100 9.59 units/год, L4 2.725 units/год, `r=3` центрально (2–4), повний обсяг 4×(probe+main),
без урахування перезапусків/завантаження ваг. Потрібен вимір на кроці 1 A100 до основного запуску.
