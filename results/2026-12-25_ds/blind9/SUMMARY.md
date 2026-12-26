# Сліпе коло 9 — зведення відгуків DeepSeek (d1–d4)

Вхід: `origin/agent2/2026-12-24-agy` @ `ba6da119`, `results/2026-12-24_agy/blind9/inputs/main_8.tex`
(побайтова копія `paper@ce49c247`, 317 рядків, SHA-256 `df85c0245034ba66afa871b7dcfaa2f7804806d88f4e5a3430097040ee8e5941`).
Чотири незалежні ізольовані сесії DeepSeek `d1`–`d4` у `/tmp/opencode/blind9/d{1..4}/` (лише `main_8.tex`), за `prompt.txt`:
Phase A без вебу й інших файлів, зафіксована до Phase B; повні тексти — `d1.md`–`d4.md` (без редагування оцінок).

| Рецензент | Soundness | Excitement | Overall | Decision | Confidence | Найсильніший пункт | (9) єдиний дефект для reject |
|---|---:|---:|---:|---|---:|---|---|
| d1 | 3.5 | 3.0 | 3.0 | borderline | 4 | sibling/placebo design (спільна база, той самий текст/токенайзер, placebo) | центральний результат лише в симуляторі, без downstream-задачі; 4-bit NLL placebo більший за ефект у 4/6 клітинок |
| d2 | 3.5 | 3.0 | 3.0 | borderline | 4 | matched sibling design із середнім за двома навченими мовами | відсутній будь-який результат кешу в реальному форматі (лише симулятор; реальні ваги — 3 пари без бази) |
| d3 | 3.0 | 3.5 | 3.0 | borderline | 4 | sibling-pair design із cancel English reference, placebo і rule-before-data accounting | відсутній другий credible controlled test (лише 1B Llama-3.2-1B, 2 сіди; Qwen3-1.7B не міряно) |
| d4 | 3.0 | 3.0 | 3.0 | borderline | 4 | дисципліна звітності: prospectively written rules, placebo, явні «не встановлено» | відсутній demonstrated adequately powered consequence KL surcharge на 4 бітах (задача неінформативна, NLL placebo > ефект) |

**Разом:** усі 4 — `borderline`; Overall `3.0` у всіх; середні S `3.25`, E `3.125`; Confidence `4/5` у всіх.
Спільні закиди: симулятор лише для кешу / брак реального кеш-виміру та downstream-валідації; конфлуенція рецепта в sibling-парах;
Qwen3-8B / 19-vs-25 плутанина в числах; перевантажений abstract і 8-сторінковий бюджет; «always» у who-pays.
Phase B усі чотири подали перевірені arXiv-посилання; повторювані знахідки: `arXiv:2608.09941`,
`arXiv:2606.00284`, `arXiv:2407.08699`.
