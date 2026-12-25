# Таблиця моделей, звірена з Hugging Face 23.12.2026

Ревізії взято з `meta.json` вимірів і `scripts/bits_measure.py`; розмір (сума параметрів у safetensors), ліцензію й базу з API Hugging Face. У пулі кешу 19 моделей, з них instruct 4. Тип визначено за назвою репозиторію.

| Модель (звідки завантажено) | Ревізія | Млрд параметрів | Тип | Де вжито | Ліцензія | База за карткою | Ревізія = нинішня |
|---|---|---|---|---|---|---|---|
| allenai/OLMo-2-0425-1B | `a1847dff` | 1.48 | base | кеш | apache-2.0 | - | так |
| BSC-LT/salamandra-2b | `f3a6092c` | 2.25 | base | кеш і ваги | apache-2.0 | - | так |
| HuggingFaceTB/SmolLM3-3B-Base | `d78a42f7` | 3.08 | base | кеш | apache-2.0 | - | так |
| ibm-granite/granite-3.3-2b-base | `c15dc681` | 2.53 | base | кеш і ваги | apache-2.0 | - | так |
| microsoft/Phi-4-mini-instruct | `cfbefacb` | 3.84 | instruct | кеш і ваги | mit | - | так |
| mistralai/Mistral-7B-v0.1 | `27d67f1b` | 7.24 | base | кеш | apache-2.0 | - | так |
| Qwen/Qwen3-1.7B-Base | `ea980cb0` | 1.72 | base | кеш | apache-2.0 | - | так |
| Qwen/Qwen3-14B-Base | `0b0bd373` | 14.77 | base | кеш | apache-2.0 | - | так |
| tiiuae/Falcon3-3B-Base | `092c29e3` | 3.23 | base | кеш і ваги | other | - | так |
| TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T | `59f6f375` | 1.10 | base | кеш і ваги | apache-2.0 | - | так |
| unsloth/gemma-2-2b-it | `457f2e15` | 2.61 | instruct | кеш і ваги | gemma | - | так |
| unsloth/gemma-2-9b-it | `fc7d4737` | 9.24 | instruct | кеш | gemma | - | так |
| unsloth/gemma-3-12b-pt | `54ba4a26` | 12.19* | base | кеш | gemma | google/gemma-3-12b-pt | так |
| unsloth/gemma-3-27b-pt | `eb493e07` | 27.43* | base | виняток, окремо | gemma | google/gemma-3-27b-pt | так |
| unsloth/gemma-3-4b-it | `bf46152c` | 4.30* | instruct | кеш | gemma | google/gemma-3-4b-it | так |
| unsloth/gemma-3-4b-pt | `52aba939` | 4.30* | base | кеш | gemma | google/gemma-3-4b-pt | так |
| unsloth/Llama-3.2-1B | `9535bd9b` | 1.24 | base | кеш | llama3.2 | meta-llama/Llama-3.2-1B | так |
| unsloth/Llama-3.2-3B | `d4446454` | 3.21 | base | кеш | llama3.2 | meta-llama/Llama-3.2-3B | так |
| unsloth/Meta-Llama-3.1-8B | `e9a141a2` | 8.03 | base | кеш | llama3.1 | - | так |
| utter-project/EuroLLM-1.7B | `539c08ef` | не вказано | base | кеш | apache-2.0 | - | ні, картку оновлено |
| allenai/OLMo-2-1124-13B | `3fefddc1` | 13.72 | base | кеш, великі | apache-2.0 | - | так |
| tiiuae/Falcon3-10B-Base | `34bb99a8` | 10.31 | base | кеш, великі | other | - | так |
| mistralai/Mistral-Nemo-Base-2407 | `a4477a2f` | 12.25 | base | кеш, великі | apache-2.0 | - | так |
| microsoft/phi-4 | `2db69c1c` | 14.66 | instruct** | кеш, великі | mit | - | так |
| speakleash/Bielik-7B-v0.1 | `ac6440af` | 7.24 | base | довчена (D2, «брат», PL) | apache-2.0 | - | так |
| LeoLM/leo-mistral-hessianai-7b | `19122019` | не вказано | base | довчена (D2, «брат», DE) | apache-2.0 | Mistral-7B-v0.1 (текст картки) | так |
| CYFRAGOVPL/Llama-PLLuM-8B-base-2412 | `5f6d2690` | 8.03 | base | довчена (D2) | llama3.1 | - | так |
| INSAIT-Institute/BgGPT-Gemma-2-2.6B-IT-v1.0 | `ce5ffcc8` | 2.61 | instruct | довчена (D2) | gemma | google/gemma-2-2b-it, google/gemma-2-2b | так |
| INSAIT-Institute/BgGPT-Gemma-2-9B-IT-v1.0 | `ce97d725` | 9.24 | instruct | довчена (D2) | gemma | google/gemma-2-9b-it, google/gemma-2-9b | так |
| INSAIT-Institute/BgGPT-Gemma-3-4B-IT | `7a911c47` | 4.30* | instruct | довчена (D2) | gemma | google/gemma-3-4B-it | так |
| INSAIT-Institute/MamayLM-Gemma-2-9B-IT-v0.1 | `c6f0a6d9` | 9.24 | instruct | довчена (D2) | gemma | google/gemma-2-9b-it, google/gemma-2-9b | так |
| INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0 | `d412311b` | 4.30* | instruct | довчена (D2) | gemma | google/gemma-3-4b-it, google/gemma-3-4b-pt | так |
| OPI-PG/Qra-1b | `a273489a` | 1.10 | base | довчена (D2) | apache-2.0 | - | так |
| OPI-PG/Qra-7b | `638ecc88` | не вказано | base | довчена (D2, «брат», PL) | llama2 | Llama-2 (текст картки) | так |
| LeoLM/leo-hessianai-7b | `88c5ac07` | не вказано | base | довчена (D2, «брат», DE); позиції `rope_scaling` 2.0 | llama2 | Llama-2-7B (текст картки) | так |
| NousResearch/Llama-2-7b-hf | `8efe6c9b` | не вказано | base | база пари Llama-2, дзеркало | - | meta-llama/Llama-2-7b-hf | так |
| occiglot/occiglot-7b-de-en | `38ade664` | не вказано | base | друга німецька на Mistral-7B | apache-2.0 | Mistral-7B-v0.1 (текст картки) | так |
| INSAIT-Institute/BgGPT-7B-Instruct-v0.2 | `27d7711b` | не вказано | instruct | болгарська на Mistral-7B, новий словник | apache-2.0 | mistralai/Mistral-7B-v0.1 | так |
| Qwen/Qwen3-0.6B-Base | `da87bfb6` | 0.60 | base | лише план у рушії й завдання | apache-2.0 | - | так |
| Qwen/Qwen3-4B | `1cfa9a72` | 4.02 | instruct | лише план у рушії й завдання | apache-2.0 | Qwen/Qwen3-4B-Base | так |

\* Разом із частиною для картинок, яка на тексті не працює; текстова частина менша, окремо не рахували.

\*\* За назвою типу не видно; `microsoft/phi-4` це модель після донавчання на інструкціях (звіт 2412.08905). Перевірити, як її назвали в `big`.

**25.12:** додано п'ять рядків (Llama-2 з двома «братами», Occiglot, BgGPT-7B); ревізії з `meta.json` core, риска в ліцензії = у цій сесії не звірено.

**24.12:** додано шість рядків (чотири моделі 10-14 млрд із пулу 24 і третя пара «братів»); ревізії з `meta.json`, решта з API Hugging Face. Ключі `references.bib` для всіх моделей є.

**На що зважити в тексті**
- **Llama і Gemma взято з дзеркал `unsloth/`,** а не зі сховищ Meta і Google. Так і писати. Що ваги однакові, тут не перевірено.
- **Картки обох MamayLM і обох BgGPT на Gemma-2 називають дві бази,** pretrained й instruct; лише BgGPT-4B називає одну, instruct. У D2 порівняння йде з instruct. На порівняння «братів» між собою це не впливає: база скорочується.
- Falcon3: ліцензія в картці `other`. EuroLLM: сховище з обмеженим доступом, ревізія виміру старіша за нинішню, розмір у картці не вказано, тож «1.7B» лише з назви.
- PLLuM-8B перейменовано на `Llama-PLLuM-8B-base-2412`; виміри записано під старою назвою.
- Розмір писати як у назві моделі, а точне число лише з цієї таблиці.
