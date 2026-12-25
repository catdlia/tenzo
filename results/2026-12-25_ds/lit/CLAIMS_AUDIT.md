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
| 72 | PN-Mix / whopays: квантований кеш за мовами, в accuracy; ML-QuantBench: 8 біт поверх квантованих ваг, KL на власних відповідях, не той самий текст | arXiv 2610.19605 (PN-Mix), github SVamseekar/whopays, github Cis-Labs-Hub/ml-quantbench | PN-Mix: mixed-precision key-cache для довгих відповідей. whopays: per-language audit of serving optimizations. ML-QuantBench: 30 мов, FP8 cache **плюс** NLL на тих самих 60 документах WMT24++ для ваг і ваг+FP8 (за `CITATION_CHECK` 24.12) | **з уточненням**: у ML-QuantBench є також NLL на тому самому тексті, не лише «не той самий текст» |
| 73 | Iakovenko & Dupont: ваги за мовами на тому самому тексті, українська включно, перплексія на англ. токен | те саме, рядок 58 | 4-біт, 9 мов з українською; FLORES+, перплексія / кількість англ. токенів | **так** (за `CITATION_CHECK`) |
| 74 | Marchisio et al. — accuracy за мовами; Marie & Fujita — переклад; Thomas — перплексія; паралельні набори вже є | arXiv 2407.03211; arXiv 2508.20893; arXiv 2608.11786 | Marchisio: multilingual accuracy/BLEU/judge, частина налаштувань також квантує активації. Marie & Fujita: PTQ перекладу, 55 мов, 5 моделей, 2/4 біт. Thomas: INT3 GPTQ, перплексія, 2–4× більше для неанглійської (у таблиці 1.19–3.23 за `CITATION_CHECK`) | **так/з уточненням** (Marchisio не лише accuracy; «2–4×» — з абстракту) |
| 75 | Kholodniak 2026: найближче для української і Q4_K_M — ваги, парні питання | arXiv 2612.23549 | 3–4B instruct, до 6 рівнів GGUF, 1800 Global-MMLU питань EN/UK; accuracy мало змінюється до 4 біт | **так** |
| 76 | Chimoto: калібрувальна мова ваг; Waskito: ваги; Borgersen & Goodwin: llama.cpp k-quants з importance matrix EN/NO/ML, одна 70B, accuracy EN/NO, значущої різниці немає | arXiv 2601.18306; ACL 2026.findings-aacl.9; arXiv 2503.03592 | Chimoto: 8 калібрувальних налаштувань, English-only vs multilingual. Borgersen: importance matrix, EN vs NO, Q4_K_S/Q3_K_S/Q2_K_S, Llama-3.3-70B, MixEval (за `CITATION_CHECK`: формати саме такі; Q2_K_S два p<0.05 не вижили корекції) | **з уточненням**: у Borgersen формати Q4_K_S/Q3_K_S/Q2_K_S, не загальні «k-quants»; Malayalam у важливості матриці — перевірити за PDF |
| 77 | KVTuner: біти кешу за шарами, без порівняння мов | arXiv 2502.04420 | layer-wise mixed-precision KV cache; мовного порівняння в абстракті немає | **так** (за назвою/абстрактом) |
| 78 | KV-CoRE: low-rank стиснення кешу, англійська найважча; перплексія в одній моделі, англ. з інших даних | arXiv 2602.05929 | SVD low-rank compressibility KV cache; у `CITATION_CHECK`: англ. найвища в 6 із 7 моделей, але є relative perplexity growth у Fig. 5 (не «лише ранг»); «англ. з інших даних» потребує звірки з PDF | **з уточненням** |
| 79 | Mekala et al.: яка ресурсна група втрачає більше, змінюється з форматом ваг | ACL 2025.emnlp-main.479 / arXiv 2505.20276 | 9.7K прикладів, 26 мов, довгі входи/виходи | **з уточненням**: `CITATION_CHECK` попереджає, що «порядок мов залежить від методу» — наше прочитання Fig. 5a; показано для ресурсних груп, не для порядку |
| 80 | John et al. 2026: одна адаптована модель проти батька, ваги, немає захисту в absolute accuracy | arXiv 2610.18343 | 14 моделей 7–10B, Bavarian/Standard German/English, BF16/8-bit GPTQ/4-bit GPTQ/AWQ, BAVGROUND 206 питань | **так** |
| 87 | Nikolic et al.: KL перестає передбачати benchmark-оцінки близько до базової моделі; Q4_K_M у цій зоні в обох когортах | ACL 2026.emnlp-industry.178 | `CITATION_CHECK`: rho −0.72 і −0.86 по всіх білдах, +0.00 і −0.24 біля базової; автори не кажуть, що KL некорисний | **так/з уточненням** |
| 89 | Petrov: нерівність ціни токенізації; Ahia: та сама нерівність у комерційних інтерфейсах; Foroutan: частка токенів належить токенізатору і падає, коли паритетність — ціль | arXiv 2305.15425; ACL 2023.emnlp-main.614; ACL 2026.acl-long.342 | Petrov: disparity from tokenization, same text different lengths. Ahia: tokenization in commercial LMs. Foroutan: Parity-Aware BPE (назва/автори/рік збігаються) | **так/частково** (Foroutan: назва підтверджена, числова частина — за PDF) |
| 91 | Pappalardo 2026: квантований output head робить частину токенів неможливими; на багатомовному словнику переважно не-латиниця | arXiv 2611.29536 | silenced tokens = жоден hidden state не зробить токен top-1; метод сертифікованих меж | **так**; твердження «переважно не-латиниця» в абстракті не видно — уточнити за PDF |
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
- Деталі, позначені «за `CITATION_CHECK`», у цьому сеансі не перечитувалися з PDF; перед поданням
  варто перевірити ще раз саме ці місця (Borgersen Malayalam/формати; Thomas «2–4×»; Mekala resource
  groups; Pappalardo «переважно не-латиниця»; KV-CoRE «англ. з інших даних»).
