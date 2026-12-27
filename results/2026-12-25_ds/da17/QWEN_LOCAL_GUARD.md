# D-A17 local Qwen2.5-0.5B guard (CPU)

Модель: `/home/illia/tenzo-refs/hf/qwen2.5-0.5b`; послідовність: перші 64 токени першого ukr FLORES-200 dev промпта (5-shot); sha256 ids `a468ad0cfd623e0c1d2145ed549ecdcc590485fa1be465f9926d1d37b9371b0d`. `gate_regime_bf16_vs_legacy32`, межі [0.75, 1.35].

| режим | u16 mean KL (режим / legacy32) | u16 ratio | u16 in range | u8 mean KL | u8 ratio | u8 in range | ok |
|---|---|---|---|---|---|---|---|
| bf16 | 1.051265710 / 1.277081304 | 0.8232 | True | 4.904021689 / 2.986971423 | 1.6418 | False | False |
| bf16_kv32 | 1.305956450 / 1.277081304 | 1.0226 | True | 3.367496449 / 2.986971423 | 1.1274 | True | True |
