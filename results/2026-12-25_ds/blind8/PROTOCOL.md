# Протокол сліпого кола 8 (третя незалежна модель — DeepSeek)

Зафіксовано **до** запуску будь-якого рецензента.

## Джерела та незмінні входи
- Гілка-джерело планів: `origin/claude/2026-12-22-critic` @ `61846e15b4c5ffba3e03fead456f482581ad91d1`.
- Вхідні файли (побайтові копії `results/2026-12-22_critic/reviews6/{short,long}.md`):
  - `inputs/short.md` — SHA-256: `29feecd1ed500a230833cce4ae175ca68f2eb527cda8c60e7cb05cc633b729dc`
  - `inputs/long.md` — SHA-256: `ab83e70cc9be14c335a1d31380e926d683fec4c967ecb5828c7a52612acfc5c0`
- П'ята рецензія: зріз `paper/latex/main_8.tex` з `origin/claude/2026-12-22-paper` @ `9f2349fabc3238917f3511ea0dab173b226f75f4`:
  - `inputs/main_8.tex` — SHA-256: `1fe2696006b29f5c138ce25e1cfcb26fa244533732fc661d5f19af667a9bb555`
- Збалансований порядок (`key.json`, як у колах 6 і 7):
  - `r1`: `short first` (`submission_1.md` ← `short.md`, `submission_2.md` ← `long.md`)
  - `r2`: `long first` (`submission_1.md` ← `long.md`, `submission_2.md` ← `short.md`)
  - `r3`: `short first`
  - `r4`: `long first`

## Шкала та запит
- База: `prompt.txt` (пункти 1–8 і 9; оцінки 1–5 із кроком 0.5 за `soundness`, `excitement`, `overall`; рішення: `accept` / `borderline` / `reject`; впевненість 1–5).
- Точний текст запиту для чотирьох рецензій планів: `prompt.txt` (той самий, що в колах 6 і 7, разом із пунктом (9)).
- Для п'ятої рецензії: окремий запит з тим самим набором пунктів, але на один файл `main_8.tex` цілком (план статті на 8 сторінок із пунктами-нотатками).

## Рішення, записані до рецензій
1. **Модель**: DeepSeek, третя незалежна родина після Claude (кола 1–6) і Gemini/agy (коло 7).
2. **Чотири окремі сеанси** (`r1`–`r4`) для планів, кожен у своєму ізольованому каталозі `/tmp/opencode/blind8/r{1..4}/`, де лежать лише `submission_1.md` і `submission_2.md`. Субагентам заборонено читати будь-які інші файли, репозиторій, `REVIEWS.md`, `BLIND7.md` і відповіді одне одного; вони не знають, який файл короткий, а який довгий.
3. **П'ята рецензія** — окремий сеанс в ізольованому каталозі `/tmp/opencode/blind8/r5/` лише з `main_8.tex`; без доступу до `REVIEWS.md`, `BLIND7.md` і чотирьох рецензій.
4. **Phase A / Phase B**: Phase A — строго без веб-пошуку й інших файлів; оцінки, рішення й текст фіксуються до Phase B. Phase B — веб-пошук пропущених робіт; рецензент включає лише ті роботи, чию сторінку/запис відкрив сам.
5. **Перевірка посилань Phase B**: після отримання відповідей перевіряю, чи названі роботи вже не цитуються в `references.bib` (гілка paper), і подаю лише відсутні там.
6. **Шкала і формат** результатів однакові для всіх п'яти рецензентів: (1) summary, (2) strong points, (3) weaknesses, (4) scores soundness/excitement/overall + decision, (5) overclaims/contradictions, (6) which stronger/by how much, (7) what would change answer, (8) confidence, (9) one flaw that would force rejection; плюс Phase B.
