# Незалежний перерахунок D2 (11 пар, NTREX, кеш)

26.12.2026, гілка `agent2/2026-12-25-ds`. Перевірка `d2_eleven.json` (коміт `84b3706c`).
Входи: сирі `windows.csv` (variant `a`, корпус `ntrex`, схеми `u8..u64`) з коміту `84b3706c` для всіх
моделей пар із `pairs.csv`; код — власний `recount_d2.py`, без імпорту `bits_support.py`/`bits_analyze.py`.
Власні числа пораховано спочатку, порівняння з `d2_eleven.json` — після цього.

Правило: `delta(model, lang)` — біти, за яких KL/токен мови дорівнює KL/токен англійської на `u16`
(4 біти), мінус 4; бутстреп — друга вибірка `default_rng(0)` (10 000 повторень по 32 вікнах);
для пари `base → adapted` `drop(lang)=delta(base,lang)-delta(adapted,lang)`,
`did = drop(taught) - середнє drop(решти неанглійських мов, крім інших навчених)`.

| Набір | наш `did` [95%] | наш `drop` [95%] | вердикт | розбіжність з `d2_eleven.json` |
|---|---|---|---|---|
| 9 пар (без двох Llama-2) | +0.553987 [0.323250, 0.805501] | +0.323993 [0.160536, 0.531557] | підтверджено | 0 |
| 11 пар (з Llama-2) | +0.525977 [0.340368, 0.736921] | +0.311239 [0.164516, 0.485649] | підтверджено | 0 |

Два нові пари: `llama-2-7b → qra-7b` (PL): drop +0.104718, did +0.385559, others −0.280841;
`llama-2-7b → leolm-llama2-7b` (DE): drop +0.402979, did +0.414313, others −0.011334.
Усі 11 `by_pair` (drop, did, others_drop), `did`, `drop`, `against_closest`, `did_by_base_family`,
`did_without_floor`, `share_positive`, `pairs`, `languages` і вердикти збіглися з `d2_eleven.json` до
`1e-12` (нуль розбіжностей у `recount_result.json`). Отже, перерахунок підтверджує D2 повністю.
