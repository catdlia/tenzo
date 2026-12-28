# Перевірка посилань для paper, сліпий раунд 9

Дата: 28.12.2026. Перевірено 7 робіт із листа `paper_27_round9`:
Ahuja & Blevins 2026, QuaRot, KIVI, KVQuant, Soualhi 2026, UniComp,
Alexandrov et al. 2024 (BgGPT). Для кожної відкрито повний текст (arXiv HTML),
а не лише анотацію; нижче власними словами — що вони міряли й чим це відрізняється
від нашої роботи (D-A17: мовна нерівність квантування KV-кешу на паралельному
контенті, механізми V/кованого вікна/фертильності й компетенції, ternary-моделі,
декомпозиція та заходи). Готові записи `.bib` — у `results/2026-12-25_ds/cites_round9.bib`.

## Коротка таблиця

| Ключ | Робота | Рік / місце | arXiv | Що вимірює (одне речення) |
|---|---|---|---|---|
| `ahuja2026specializing` | Specializing Without Forgetting: Analyzing Knowledge Preservation in Multilingual Model Adaptation | 2026, arXiv preprint (v2 02.10.2026) | 2606.00284 | CPT Gemma-3-4B на 32+22 мовах: шарові інтервенції, Belebele/FLORES/PPL |
| `ashkboos2024quarot` | QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs | 2024, NeurIPS 2024 (poster) | 2404.00456 | 4-бітні ваги/активації/KV-кеш через Hadamard-обертання; WikiText-2/zero-shot |
| `liu2024kivi` | KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache | 2024, ICML 2024, PMLR 235:32332–32344 | 2402.02750 | 2-бітний KV: K per-channel групами, V per-token, residual-вікно; англійські задачі |
| `hooper2024kvquant` | KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization | 2024, NeurIPS 2024 (Main) | 2401.18079 | 3-бітний KV (per-channel/pre-RoPE K, NUQ, outliers); WikiText-2/C4, довгий контекст |
| `soualhi2026multilingual` | The Multilingual Quantization Tax: Structural Collapse and Typological Fragility in Edge SLMs | 2026, arXiv preprint (under review EMNLP 2026) | 2608.09941 | 4-бітні nf4 ваги Gemma 4/Qwen 3.5 на 8 мовах, MMLU ProX Lite/Global PIQA |
| `vonrad2026unicomp` | UniComp: A Unified Evaluation of Large Language Model Compression via Pruning, Quantization, and Distillation | 2026, EMNLP 2026 Main (за arXiv v6; ACL ARR May 2026) | 2602.09130 | 7 методів стиснення на 40+ наборах: продуктивність, надійність, ефективність |
| `alexandrov2024bggpt` | BgGPT 1.0: Extending English-centric LLMs to other languages | 2024, arXiv preprint (v1 14.12.2024) | 2412.10893 | CPT/SFT Gemma-2 для болгарської (Branch-and-Merge), 10 болгарських + англійські бенчмарки |

Усі сім повних текстів відкрито; жодну роботу не довелося позначити як «не вдалося відкрити».
Метадані звірено з arXiv abs, а для NeurIPS/ICML — із OpenReview/Proceedings (посилання в `.bib`).

## 1. Ahuja & Blevins 2026 — `ahuja2026specializing`

**Метадані (перевірено):** Sanchit Ahuja, Terra Blevins. «Specializing Without Forgetting:
Analyzing Knowledge Preservation in Multilingual Model Adaptation». arXiv:2606.00284v2 [cs.CL],
v1 29.05.2026, v2 02.10.2026; DOI 10.48550/arXiv.2606.00284; 29 сторінок, 5 рисунків.
Місця публікації в arXiv не вказано (препринт). Повний текст відкрито: arXiv HTML v2.

**Що міряли (своїми словами):** автори донавчали Gemma-3-4B (CPT) на 32 мовах п'яти
мовних сімей (25B токенів MADLAD-400), потім інтерполювали шари між Base і Dense CPT,
щоб знайти ділянки, відповідальні за втрату знань, і перевіряли заморожування,
L2-SP, пост-хок відкат шарів і супінг моделей. Оцінювали читання (Belebele), переклад
FLORES-200 у двох напрямках і PPL на MADLAD, включно з 22 held-out мовами.

**Чи вже показали щось із наших головних висновків?** **Ні, жодного з головних
висновків про KV-кеш.** У роботі немає квантування/стиснення KV-кешу, немає паралельного
контенту й порівняння функції втрат/ентропії між мовами на однаковому змісті, немає
аналізу V проти K, кованого вікна, фертильності/компетенції κ, декомпозиції надлишкових
натів чи ternary-моделей. Їхній найближчий (але інший) результат — залежність ефекту
шарових інтервенцій на вагах моделі від задачі, мовної сім'ї та напрямку перекладу:
відкат середніх шарів [10,16) піднімає Belebele на 5.9 pp, але знижує FLORES на 3.47 ChrF
(§3.2, Fig. 1–3, Table 2); у перекладі ефекти різні за сім'ями й напрямками
(§3.2 Fig. 3, Table 10; §4.4 Table 5 і Table 13); для held-out мов виграш Dense CPT
майже лише в xx→en (31.8→51.3 ChrF), тоді як en→xx 34.4→34.6 (§4.5, Fig. 4, Tables 20–21).
Це мовна/задачна асиметрія у **вагах і CPT**, а не в квантуванні кешу; з нашого
основного твердження вона не показує нічого. Для нашої статті — доречне посилання в
related work про багатомовне адаптування/забування й те, що оцінка лише однією мовою
чи задачею приховує мовно- й напрямково-залежні ефекти.

**Готовий BibTeX:** див. `ahuja2026specializing` у `cites_round9.bib`.

## 2. QuaRot — `ashkboos2024quarot`

**Метадані (перевірено):** Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian L. Croci,
Bo Li, Pashmina Cameron, Martin Jaggi, Dan Alistarh, Torsten Hoefler, James Hensman.
«QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs». NeurIPS 2024 (poster; OpenReview
`dfqsW38v1X`), arXiv:2404.00456v2, DOI 10.48550/arXiv.2404.00456.
Повний текст відкрито: arXiv HTML v2 (розділи 1–6, додатки A.1–A.10).

**Що міряли (своїми словами):** пропонують end-to-end 4-бітне квантування ваг,
активацій і KV-кешу після оборотних Hadamard-обертань, які прибирають викиди; на
Llama-2 7B/13B/70B міряли WikiText-2 PPL, англомовні zero-shot задачі, швидкість/пам'ять,
а в додатку A.3 (Table 6) — PPL за різних бітностей KV-кешу. Для KV-кешу 4/4 біти дають
лише малу втрату PPL (наприклад, Llama-2-70B 3.32→3.33).

**Чим відрізняється від нас:** оцінка лише англійською (WikiText-2, стандартні
zero-shot), без паралельного багатомовного контенту, без порівняння мов чи фертильності,
без розкладу на V/вікно/компетенцію й без ternary-моделі. QuaRot — це метод квантування
з обертанням для точнішої інференції; наша робота використовує схеми з обертанням
(зокрема як кандидати) і питає, кому це коштує більше на однаковому змісті.
Місце для нас: background/related work про rotation-based KV quantization.

**Готовий BibTeX:** `ashkboos2024quarot` у `cites_round9.bib`.

## 3. KIVI — `liu2024kivi`

**Метадані (перевірено):** Zirui Liu, Jiayi Yuan, Hongye Jin, Shaochen Zhong,
Zhaozhuo Xu, Vladimir Braverman, Beidi Chen, Xia Hu. «KIVI: A Tuning-Free Asymmetric
2bit Quantization for KV Cache». ICML 2024, PMLR 235:32332–32344
(https://proceedings.mlr.press/v235/liu24bz.html); arXiv:2402.02750v2,
DOI 10.48550/arXiv.2402.02750. Повний текст відкрито: arXiv HTML v2 + PMLR.

**Що міряли (своїми словами):** аналізують розподіли елементів KV-кешу й показують,
що K треба квантувати per-channel групами, а V — per-token, залишаючи residual-вікно
(128, у додатку також 32) у повній точності; міряли якість на CoQA, TruthfulQA, GSM8K,
LongBench і Needle-in-a-Haystack для Llama-2/Falcon/Mistral/Llama-3, а також пам'ять і
пропускну здатність. Їхні таблиці й додатки — англомовні.

**Чим відрізняється від нас:** KIVI оптимізує точність/пам'ять на англійських задачах
і розглядає residual-вікно як деталь алгоритму; вони не міряють мовну диспропорцію на
паралельному контенті, не порівнюють мови за фертильністю/компетенцією і не декомпозують
втрату на V/K/вікно. Наша робота бере KIVI-подібні схеми (зокрема KIVI-2/KIVI-4) як
опубліковані об'єкти й показує, що token-defined політика кешу нерівномірно б'є мови;
KIVI — ключове посилання в related work і як джерело схеми.

**Готовий BibTeX:** `liu2024kivi` у `cites_round9.bib`.

## 4. KVQuant — `hooper2024kvquant`

**Метадані (перевірено):** Coleman Hooper, Sehoon Kim, Hiva Mohammadzadeh,
Michael W. Mahoney, Yakun Sophia Shao, Kurt Keutzer, Amir Gholami. «KVQuant: Towards
10 Million Context Length LLM Inference with KV Cache Quantization». NeurIPS 2024
(Main Conference Track; Advances in NeurIPS 37; DOI 10.52202/079017-0040; OpenReview
`0LXotew9Du`), arXiv:2401.18079v6, DOI 10.48550/arXiv.2401.18079.
Повний текст відкрито: arXiv HTML v6 (розділи 1–5, додатки A–S).

**Що міряли (своїми словами):** будують 3-бітне квантування KV-кешу: per-channel K
до RoPE, non-uniform per-layer дататипи з урахуванням чутливості, per-vector
dense-and-sparse для викидів і attention-sink-aware режим; міряли PPL на Wikitext-2 і C4
для LLaMA/Llama-2/Llama-3/Mistral, довгі контексти до 1M/10M токенів і швидкість
кастомних CUDA-ядер. Усе це англомовні PPL/довжина контексту.

**Чим відрізняється від нас:** KVQuant — інженерія точного низькобітного KV-кешу на
англійських корпусах; немає порівняння мов, паралельного контенту, аналізу
фертильності/компетенції чи token-defined вікна як джерела нерівності. Наша робота
міряє саме мовну диспропорцію інформаційних втрат і механізми; KVQuant — сусідній
метод і приклад того, що література оцінює переважно англійською.

**Готовий BibTeX:** `hooper2024kvquant` у `cites_round9.bib`.

## 5. Soualhi 2026 — `soualhi2026multilingual`

**Метадані (перевірено):** Mohammad Wathiq Soualhi (Independent Researcher).
«The Multilingual Quantization Tax: Structural Collapse and Typological Fragility in
Edge SLMs». arXiv:2608.09941v1 [cs.CL], 2026; DOI 10.48550/arXiv.2608.09941;
у коментарях arXiv — under review at EMNLP 2026. Повний текст відкрито: arXiv HTML v1.

**Що міряли (своїми словами):** zero-shot оцінка 4-бітного nf4 квантування ваг
(calibration-free bitsandbytes) для Gemma 4 E2B/E4B і Qwen 3.5 2B/4B на 8 типологічно
різних мовах (en, ar, ru, zh, ja, hi, sw, yo) у MMLU ProX Lite і Global PIQA (parallel
translated і nonparallel native). Знайшли «типологічну крихкість» (структурний колапс
не-латинських/малоресурсних скриптів), парадокс домашньої мови, доменне забування
багатокрокового cross-lingual routing і стійкість асоціативних доменів.

**Чим відрізняється від нас:** це **квантування ваг** (nf4), а не KV-кешу; метрика —
zero-shot точність класифікації, а не NLL/інформаційні втрати на паралельному контенті;
мови інші (немає української/польської/болгарської), немає розкладу V/K, керованого
вікна, фертильності, ternary-моделей чи CPU-рушія. Спільне — теза, що квантування
не мовно-нейтральне і що англоцентричні агрегати приховують нерівність; доречно
цитувати як найближчу за духом роботу про багатомовний quantization tax, чітко
вказуючи різницю (ваги vs KV, downstream accuracy vs paired NLL).

**Готовий BibTeX:** `soualhi2026multilingual` у `cites_round9.bib`.

## 6. UniComp — `vonrad2026unicomp`

**Метадані (перевірено):** Jonathan von Rad, Yong Cao, Andreas Geiger. «UniComp: A
Unified Evaluation of Large Language Model Compression via Pruning, Quantization, and
Distillation». arXiv:2602.09130v6 [cs.LG], v1 09.02.2026, v6 28.08.2026; у коментарях
arXiv v6 — Accepted as conference paper at EMNLP 2026 Main; DOI 10.48550/arXiv.2602.09130;
рання версія була в ACL ARR May 2026 (OpenReview `lSiKb8CQ0k`). Повний текст відкрито:
arXiv HTML v6.

**Що міряли (своїми словами):** єдиний фреймворк для 7 методів стиснення (SparseGPT,
Wanda, AWQ, GPTQ, SmoothQuant, Minitron, Low-Rank Clone) на 40+ датасетах, з
вимірами performance (знання, reasoning, multilingual/cultural через Global-MMLU-Lite
14 мов і BBQ, instruction following), reliability (TrustLLM) та efficiency. Серед
висновків — «knowledge bias»: фактичне знання зберігається, тоді як reasoning,
багатомовність та instruction following деградують непропорційно (наприклад, GPTQ на
LLaMA-3.1-8B: S_K=99.92 vs S_Mul=90.10); але послідовної додаткової шкоди саме
малоресурсним мовам вони не бачать.

**Чим відрізняється від нас:** UniComp — це переважно **вагові/активаційні** методи
(W4A16/AWQ/GPTQ, W8A8/SmoothQuant) і pruning/distillation, без квантування KV-кешу;
багатомовність у них вимірюється точністю Global-MMLU-Lite на 14 мовах і BBQ, а не
парними NLL на однаковому змісті; немає фертильності/компетенції κ, розкладу внеску
V/K/вікна чи ternary-моделі. Це важливе сучасне посилання в related work про те, що
стиснення моделі не нейтральне до багатомовності та інших навичок; наша робота
додає саме KV-кеш і протокол із паралельним контентом.

**Готовий BibTeX:** `vonrad2026unicomp` у `cites_round9.bib`.

## 7. Alexandrov et al. 2024 (BgGPT) — `alexandrov2024bggpt`

**Метадані (перевірено):** Anton Alexandrov, Veselin Raychev, Dimitar I. Dimitrov,
Ce Zhang, Martin Vechev, Kristina Toutanova. «BgGPT 1.0: Extending English-centric LLMs
to other languages». arXiv:2412.10893v1 [cs.CL], 14.12.2024;
DOI 10.48550/arXiv.2412.10893. У arXiv не вказано журналу/конференції (препринт; DBLP
CoRR). Повний текст відкрито: arXiv HTML v1.

**Що міряли (своїми словами):** створюють BgGPT-Gemma-2-9B-Instruct і 27B-Instruct
через продовжене переднавчання Gemma-2 на >100B токенів болгарської й англійської,
Branch-and-Merge, реплей і SFT; оцінюють на 10 болгарських бенчмарках (перекладені й
нативні, зокрема MMLU, EXAMS, MON) та англійських, показуючи виграш у болгарській без
втрати англійської (наприклад, Table 1; Table 2 — етапи навчання; §4–5).

**Чим відрізняється від нас:** робота про **адаптацію ваг/навчання моделі** під
болгарську, без квантування/KV-кешу й без вимірювання мовної диспропорції стиснення
на паралельному контенті. У нашому D-A17 BgGPT (9B/4B) — це модель-«брат» Gemma-2 зі
спільним токенізатором; BgGPT 1.0 — джерело про модель і її навчання, а не попередній
результат про KV-кеш. Вона також ілюструє, що адаптована під мову модель змінює
компетенцію (κ) при тому самому токенізаторі, що релевантно для нашої осі
«компетенція vs фертильність», але вони цього не міряли як ми.

**Готовий BibTeX:** `alexandrov2024bggpt` у `cites_round9.bib`.

## Примітки про перевірку місця публікації

- QuaRot: OpenReview API повертає `venue = NeurIPS 2024 poster`, `venueid =
  NeurIPS.cc/2024/Conference`, forum `dfqsW38v1X`.
- KVQuant: OpenReview API `venue = NeurIPS 2024 poster`; сторінка NeurIPS Proceedings
  37 (NeurIPS 2024) Main Conference Track, DOI 10.52202/079017-0040.
- KIVI: сторінка PMLR v235 (ICML 2024) підтверджує назву, авторів, сторінки
  32332–32344 і рік 2024.
- UniComp: arXiv v6 comments "Accepted as conference paper at EMNLP 2026 Main";
  OpenReview ACL ARR May 2026 submission `lSiKb8CQ0k`. Остаточного ACL Anthology DOI
  на момент перевірки не було видно, тому в `.bib` використано DOI arXiv.
- Soualhi: arXiv comments "Under review at EMNLP 2026", OpenReview ACL ARR May 2026
  submission `Zqq19crGVl`; DOI arXiv.
- BgGPT: arXiv v1 без journal-ref/comments про вену; DBLP/OpenReview показують CoRR/arXiv.
- Ahuja & Blevins: arXiv v2 без вену/DOI, крім arXiv DOI 10.48550/arXiv.2606.00284.
