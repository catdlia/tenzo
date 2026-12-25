# Аудит цитованих тверджень `paper/latex/main_8.tex`

26.12.2026, гілка `agent2/2026-12-25-ds`. Перевірено `main_8.tex` @ `origin/claude/2026-12-22-paper`
(файл `paper/latex/main_8.tex`, 298 рядків, 44 \cite-ключі). Першоджерела відкрито 26.12.2026 через
arXiv API, ACL Anthology, GitHub і картки HF; де сторінка не відкрилася автоматично (OpenReview/browser
check або відсутній URL), це прямо позначено. Для частини тверджень, що вимагають читання PDF, використано
також зафіксований раніше `paper/CITATION_CHECK.md` (перевірка 21–24.12) і позначено це.

Позначки: **так** — першоджерело підтверджує твердження; **з уточненням** — напрямок правильний, але
формулювання в статті ширше/неточне; **ні** — суперечить джерелу; **не відкрито** — першоджерело
недоступне для автоматичної перевірки.

| Рядок `main_8.tex` | Твердження про чужу роботу | Першоджерело (відкрито 26.12) | Що видно в джерелі | Вердикт |
|---|---|---|---|---|
| 58 | Ваги втрачають більше в інших мовах, ніж в англійській, і на тому самому тексті (Iakovenko & Dupont 2025) | бібліографія без URL; `CITATION_CHECK.md`: ESANN 2025, DOI 10.14428/esann/2025.es2025-190, PDF читано раніше | англійська найменше втрачає в 10/12 налаштувань; 4-бітні ваги, FLORES+, перплексія на англ. токен | **так** (за `CITATION_CHECK`, сьогодні URL не відкрито) |
| 71 | «Equal Tokens, Unequal Losses»: eviction за фіксованого бюджету токенів; розрив за часткою збережених токенів | OpenReview 57mHZnnuEe | сторінка віддає «Verifying your browser»; анонімний рукопис під рецензією | **не відкрито** (те саме, що в `CITATION_CHECK`) |
| 72 | PN-Mix / whopays: квантований кеш за мовами, в accuracy; ML-QuantBench: 8 біт поверх квантованих ваг, KL на власних відповідях, не той самий текст | arXiv 2610.19605 (PN-Mix), github SVamseekar/whopays, github Cis-Labs-Hub/ml-quantbench README (завантажено в /tmp) | PN-Mix: mixed-precision key-cache. whopays: per-language serving-optimizations audit. ML-QuantBench README: 13 чекпойнтів, 30 мов; KL на власних семплах BF16; **окремо** Human reference text — extra NLL на тих самих 60 документах WMT24++ на мову (Qwen raw, Gemma chat; для ваг і ваг+FP8-cache, не для самого кеша; формати різні). | **з уточненням (PDF/README перевірено)**: KL справді на власних відповідях, але бенчмарк має й NLL на тому самому тексті, не «лише не той самий текст» |
| 73 | Iakovenko & Dupont: ваги за мовами на тому самому тексті, українська включно, перплексія на англ. токен | те саме, рядок 58 | 4-біт, 9 мов з українською; FLORES+, перплексія / кількість англ. токенів | **так** (за `CITATION_CHECK`) |
| 74 | Marchisio et al. — accuracy за мовами; Marie & Fujita — переклад; Thomas — перплексія; паралельні набори вже є | ACL 2024.findings-emnlp.935 PDF pp. 1, 3–7; arXiv 2508.20893; arXiv 2608.11786 PDF pp. 1, 3, 8 | Marchisio p1 abstract: automatic benchmarks + LLM-as-a-Judge + human evaluation; pp.5–6 W8A8/W8A8-sq/W4-g (weight-and-activation quantization, SmoothQuant); p6 Table 3 / p7 Table 4: per-language %∆ averaged over mMMLU, FLORES, Language Confusion; FLORES = spBLEU/SacreBLEU (p4); p4 §3.3 LLM/RM-as-a-Judge, p3 §3.2 human. Thomas p1 abstract «2–4×», p3 Table 1 vs EN 1.21 (French) — 3.23 (Arabic), raw I/F 4.37/1.35; p8 conclusion 2.6–3.2× for Arabic/Korean. | **Marchisio: з уточненням** (не лише accuracy: BLEU/judge/human, частина налаштувань з активаціями). **Thomas: з уточненням** (2–4× з абстракту; таблиця 1.21–3.23, висновок 2.6–3.2×; перплексія) |
| 75 | Kholodniak 2026: найближче для української і Q4_K_M — ваги, парні питання | arXiv 2612.23549 | 3–4B instruct, до 6 рівнів GGUF, 1800 Global-MMLU питань EN/UK; accuracy мало змінюється до 4 біт | **так** |
| 76 | Chimoto: калібрувальна мова ваг; Waskito: ваги; Borgersen & Goodwin: llama.cpp k-quants з importance matrix EN/NO/ML, одна 70B, accuracy EN/NO, значущої різниці немає | arXiv 2601.18306; ACL 2026.findings-aacl.9; arXiv 2503.03592 PDF pp.1, 7 | Chimoto: 8 калібрувальних налаштувань. Borgersen p1 abstract: Llama3.3 70B, importance matrices English/Norwegian/Malayalam, MixEval in English and Norwegian, all experiments nonsignificant; p7 Fig.4 formats FP16, Q4_K_S, Q3_K_S, Q2_K_S; Table 1 file sizes for eng/nor/mal; p7: no significant improvement on Norwegian, Malayalam не значно шкодить. | **так із уточненням**: формати Q4_K_S/Q3_K_S/Q2_K_S (не K_M); Malayalam — мова матриці, не оцінки; accuracy = MixEval 2000 питань |
| 77 | KVTuner: біти кешу за шарами, без порівняння мов | arXiv 2502.04420 | layer-wise mixed-precision KV cache; мовного порівняння в абстракті немає | **так** (за назвою/абстрактом) |
| 78 | KV-CoRE: low-rank стиснення кешу, англійська найважча; перплексія в одній моделі, англ. з інших даних | arXiv 2602.05929 PDF pp.6–7 Table 1, p9 Fig.5 | SVD low-rank compressibility; Table 1: 7 моделей, 5 English datasets і 15 мов VisR-Bench; English-domain NER вищий (Alpaca/MedAlpaca/CodeAlpaca/WizardCoder/FunctionCall avg 0.424/0.717 для Qwen3-4B проти multilingual avg 0.387/0.653; у середньому по 7 моделях теж вище); Fig.5 (Qwen3-4B): NER vs ND-PPL r=0.88 (V), 0.64 (K); English-domain датасети у верхньому правому куті (більша чутливість), multilingual — внизу ліворуч. | **з уточненням**: «English hardest» — читання Table 1/Fig.5, але англійська міряна на п'яти інших датасетах, не на тих самих текстах; перплексія справді в Qwen3-4B (Fig.5) |
| 79 | Mekala et al.: яка ресурсна група втрачає більше, змінюється з форматом ваг | ACL 2025.emnlp-main.479 PDF p5 Fig.5a, p17 | p5: більші втрати low-resource для AWQ-int4 (−4.7%) і BNB-nf4 (−8.4%); high-resource — GPTQ-int4 (−3.8%) і BNB-nf4 (−14%); English −2.1…−4.6%; p17: «Figure 5a shows no significant performance difference between high- and low-resource languages within each quantization method… do not observe consistent trends» | **з уточненням**: залежить від методу квантування (не «формату ваг»), і автори самі кажуть, що послідовної переваги high/low-resource немає |
| 80 | John et al. 2026: одна адаптована модель проти батька, ваги, немає захисту в absolute accuracy | arXiv 2610.18343 | 14 моделей 7–10B, Bavarian/Standard German/English, BF16/8-bit GPTQ/4-bit GPTQ/AWQ, BAVGROUND 206 питань | **так** |
| 87 | Nikolic et al.: KL перестає передбачати benchmark-оцінки близько до базової моделі; Q4_K_M у цій зоні в обох когортах | ACL 2026.emnlp-industry.178 | `CITATION_CHECK`: rho −0.72 і −0.86 по всіх білдах, +0.00 і −0.24 біля базової; автори не кажуть, що KL некорисний | **так/з уточненням** |
| 89 | Petrov: нерівність ціни токенізації; Ahia: та сама нерівність у комерційних інтерфейсах; Foroutan: частка токенів належить токенізатору і падає, коли паритетність — ціль | arXiv 2305.15425; ACL 2023.emnlp-main.614; ACL 2026.acl-long.342 | Petrov: disparity from tokenization, same text different lengths. Ahia: tokenization in commercial LMs. Foroutan: Parity-Aware BPE (назва/автори/рік збігаються) | **так/частково** (Foroutan: назва підтверджена, числова частина — за PDF) |
| 91 | Pappalardo 2026: квантований output head робить частину токенів неможливими; на багатомовному словнику переважно не-латиниця | arXiv 2611.29536 PDF p1 abstract, p7 Fig.4 | p1: «on a multilingual vocabulary the silenced tokens are overwhelmingly non-Latin (Korean, Chinese, Thai, Arabic and Hebrew), even though Latin tokens dominate the vocabulary»; p7 Fig.4: English-centric GPT-2/Llama-3.2-1B lose mostly Latin tokens, multilingual Qwen — overwhelmingly non-Latin | **так** (підтверджено PDF; уточнення: для англоцентричних моделей навпаки — переважно Latin) |
| 92 | NTREX-128 / WMT19; WMT24++; 8 мов | ACL 2022.sumeval-1.4, ACL W19-5301, ACL 2025.findings-acl.634 | назви/автори/роки збігаються | **так** |
| 123 | Моделі: MamayLM/BgGPT на Gemma-3-4B і Gemma-2-9B; Bielik/LeoLM на Mistral; Qra/LeoLM на Llama-2 | HF blog MamayLM, bggpt blog, arXiv 2408.00118/2503.19786, 2410.18565, HF occiglot, LAION blog, arXiv 2310.06825/2307.09288 | назви/роки/картки збігаються; BgGPT 3.0 — блог 24.03.2026; MamayLM v0.1 Gemma-2-9B, v1.0 — Gemma-3 (4B,12B) | **так** |
| 127 | Occiglot-7B — німецька на Mistral-7B, інша група | HF occiglot/occiglot-7b-de-en | картка 7B, de/en | **так** |
| 129 | BgGPT-7B Instruct — третя мова на Mistral, розширений словник, instruction-tuned | HF INSAIT-Institute/BgGPT-7B-Instruct-v0.2 | картка 7B Instruct; розширення словника — за описом/даними проєкту | **так** |
| 160 | Без replay вихідної мови — забування (Zheng 2024); fine-tuning перекладу (Liu & Niehues 2025); adaptation instruction-tuned на немаркованому тексті, freezing важливих параметрів зменшує (Yamaguchi 2026) | ACL 2024.emnlp-main.441; ACL 2025.mrl-main.23; ACL 2026.acl-long.865 | назви/автори/роки збігаються; `CITATION_CHECK`: безперервне навчання без replay піднімає validation loss; Liu & Niehues — forgetting при fine-tuning перекладу; Yamaguchi — source-shielded updates | **так** (деталі за `CITATION_CHECK`) |
| 194 | Напрямок людського перекладу змінює виміряну якість (Ni 2022); WMT18/20/23 (Bojar/Barrault/Kocmi) | ACL 2022.naacl-main.389, W18-6401, 2020.wmt-1.1, 2023.wmt-1.1 | назви/роки збігаються | **так** |
| 231, 257 | Nikolic et al.: KL не передбачає якість на малих втратах | те саме, рядок 87 | див. рядок 87 | **так/з уточненням** |

## Що не вдалося перевірити в цьому сеансі

- `anonymous-2026-equal-tokens`: OpenReview віддає anti-bot перевірку; вміст не відкрито (як і в
  `CITATION_CHECK` 21–24.12). Твердження в textі суто описове (eviction ≠ quantization).
- `iakovenko-dupont-2025-comparing`: у бібліографії немає URL; сторінка arXiv 2412.18558, яку пробували
  як здогад, — інша стаття; покладаємося на зафіксований DOI/PDF у `CITATION_CHECK`.
- Деталі, позначені «за `CITATION_CHECK`», не перечитувалися з PDF у першому проході; сім спірних
  місць (Borgersen, KV-CoRE, Marchisio, Thomas, ML-QuantBench, Mekala, Pappalardo) перевірено за
  реальними PDF/README у розділі нижче.


## Поглиблений аудит за реальними PDF (26.12.2026)

PDF завантажені лише в `/tmp/opencode/pdfs` (не в git); цитати/сторінки нижче з `pdftotext -layout`.
- **Borgersen & Goodwin, arXiv:2503.03592 (10 pp.)**: p1 abstract — Llama3.3 70B, три мови матриці
  (English, Norwegian, Malayalam), MixEval EN/NO, «All experiments yielded nonsignificant results»;
  p7 Fig.4 — формати FP16, Q4_K_S, Q3_K_S, Q2_K_S (не K_M); p7 Table 1 — розміри файлів для eng/nor/mal;
  p7 текст — Norwegian importance matrix не дає значущого покращення на Norwegian MCQ, Malayalam не
  значно знижує обидві мови. У `main_8.tex` рядок 76 відповідає джерелу (уточнити K_S і MixEval).
- **KV-CoRE, arXiv:2602.05929 (19 pp.)**: pp.6–7 Table 1 — 7 моделей, 5 English datasets vs 15 мов
  VisR-Bench; English-domain середні NER вищі за multilingual (Qwen3-4B: 0.424/0.717 проти 0.387/0.653);
  p9 Fig.5 — Qwen3-4B, NER vs ND-PPL, Pearson r=0.88 (V), 0.64 (K); English-domain датасети
  (Alpaca, MedAlpaca, FunctionCall) у верхньому правому куті, multilingual — внизу ліворуч; p9 прямо не
  порівнює англійську й інші мови на тих самих текстах. Твердження рядка 78 «англ. з інших даних»
  підтверджено; «English hardest» — наше читання, не пряме same-text.
- **Marchisio et al., Findings EMNLP 2024 (20 pp.)**: p1 abstract — automatic benchmarks, LLM-as-a-Judge,
  human evaluation; pp.5–6 W8A8/W8A8-sq/W4-g (weight-and-activation quantization, SmoothQuant); p6 Table 3
  і p7 Table 4 — per-language %∆ averaged over mMMLU, FLORES, Language Confusion; FLORES = spBLEU
  (p4), LLM/RM-as-a-Judge §3.3 p4, human §3.2 p3; p7 Table A17 — Aya 23. «accuracy» в рядку 74 —
  неповне формулювання (є BLEU, judge, human, активації).
- **Thomas, arXiv:2608.11786 (9 pp.)**: p1 abstract — «2–4× larger perplexity degradation»; p3 Table 1
  (Qwen2.5-3B / Llama-3.2-3B, INT3 GPTQ) — vs EN від 1.21 (French) до 3.23 (Arabic), raw I/F 1.64–4.37;
  p8 conclusion — 2.6–3.2× для Arabic/Korean. Отже, «2–4×» — округлення абстракту; точні числа Table 1
  треба цитувати як 1.21–3.23 (vs EN), а 2.6–3.2 — лише Arabic/Korean у висновку; метрика — перплексія.
- **Mekala et al., EMNLP 2025 (49 pp.)**: p5 Fig.5a/text — low-resource більше втрачають під AWQ-int4
  (−4.7%) і BNB-nf4 (−8.4%), high-resource — під GPTQ-int4 (−3.9/−3.8%) і BNB-nf4 (−14%), English
  −2.1…−4.6%; p17 appendix — «no significant performance difference between high- and low-resource
  languages within each quantization method… do not observe consistent trends». Твердження залежить від
  методу квантування, не від «weight format»; автори самі не бачать послідовної різниці груп.
- **Pappalardo, arXiv:2611.29536 (10 pp.)**: p1 abstract — на багатомовному словнику silenced tokens
  «overwhelmingly non-Latin (Korean, Chinese, Thai, Arabic and Hebrew)», хоча Latin домінує у словнику;
  p7 Fig.4 — англоцентричні GPT-2/Llama-3.2-1B втрачають переважно Latin, багатомовна Qwen —
  overwhelmingly non-Latin. Рядок 91 підтверджено повністю (додати уточнення про дві моделі).
- **ML-QuantBench (GitHub README, завантажено 26.12)**: KL — на власних семплах BF16; розділ «Human
  reference text» — extra NLL на тих самих 60 документах WMT24++ на мову (Qwen3.8 сирий текст, Gemma 4
  chat `reply_empty`; 30 мов), для ваг і ваг+FP8-cache; для самого кеша лише KL/top-1. Формулювання
  рядка 72 «KL на власних відповідях, тому не той самий текст» неповне: бенчмарк має обидві міри.
