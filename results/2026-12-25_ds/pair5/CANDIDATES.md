# П'ята пара: кандидати з Hugging Face (25.12.2026)

Пошук через публічний Hugging Face API (`/api/models`, фільтри `base_model:` і пошук за мовами) та відкриті сторінки карток
(`README.md` через `huggingface.co/<id>/raw/main/README.md`). Вказано лише те, що видно на відкритих картках/у метаданих HF.
`sha` — коміт репозиторію моделі з HF API на 25.12.2026; ревізія базової моделі в картці зазвичай не вказана — наведено
поточний HEAD базового репозиторію HF і, де є, пін із нашого `bits_measure.py`.

## 1. Llama-3.1-8B — PLLuM і Krikri (слов'янська + грецька) — головний кандидат

| | PLLuM (PL) | Krikri (EL) |
|---|---|---|
| Картка | https://huggingface.co/CYFRAGOVPL/Llama-PLLuM-8B-base-2412 (стара назва `Llama-PLLuM-8B-base` редиректить сюди) | https://huggingface.co/ilsp/Llama-Krikri-8B-Base |
| Коміт репо | `5f6d2690f0011813f7b5ac445057dac0fb13fcfc` | `0383614fccad6679644b03319b3841d927a0db3f` |
| База на картці | Llama3.1-8B (`meta-llama/Llama-3.1-8B`, посилання в таблиці картки) | Llama-3.1-8B (`meta-llama/Llama-3.1-8B`, текст картки) |
| Ревізія бази | картка не фіксує; у нашому `bits_measure.py`: `unsloth/Meta-Llama-3.1-8B` @ `e9a141a2091ea561b96483212645a2a05e6f99fc`; HF HEAD `meta-llama/Llama-3.1-8B` = `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b` | те саме |
| Мова | польська | грецька (+ англійська) |
| Обсяг довчання | картка: моделі з повністю відкритою ліцензією — continual pretraining ~30 млрд токенів польської (інші, nc, — до 150 млрд; картка також пише «~150B… ~28B доступні для fully open») | картка: 110 млрд токенів (91 млрд корпусу, апсемплено): 56.7 млрд грецька, 21 млрд англійська, 5.5 млрд паралельні, 7.8 млрд math/code |
| Ліцензія | Llama 3.1 Community License | Llama 3.1 Community License |
| Розмір | 8B (HF safetensors total 8,030,261,248) | 8B (HF safetensors total 8,202,227,712) |
| Застереження | — | розширений словник (грецькі токени), тож вердикт на той самий текст + на токен окремо (як у PLAN §23 D-A20) |

Це вже зафіксована в PLAN §23 пара D-A20; картки відкрито, обидві моделі відкриті без ручного доступу.

## 2. Llama-3.1-8B — PLLuM (PL) / Swallow v0.1 (JA) — слов'янська + японська, але база в картці не уточнена

- Картка: https://huggingface.co/tokyotech-llm/Llama-3.1-Swallow-8B-v0.1
  (коміт `c897efee9bf06538ad51f14a68eedcb811946555`), 8B (8,030,261,248), ліцензія Llama 3.1, мови en/ja.
- Картка каже: «built by continual pre-training on the Meta Llama 3.1 models» (посилання на колекцію, не на конкретний репозиторій),
  ~200 млрд токенів (японський вебкорпус Swallow Corpus v2, японська/англійська Вікіпедія, math/code).
- **Чому не готовий кандидат:** картка не називає, чи це Llama-3.1-8B Base чи Instruct, і не вказує ревізію бази
  (`base_model` у metadata HF відсутній). Для v0.5 картка вже явно вказує `meta-llama/Llama-3.1-8B-Instruct`
  (210 млрд токенів, ліцензія Llama 3.3 + Gemma Terms) — це інша база, не та сама, що в PLLuM/Krikri.
  Якщо підтвердити, що v0.1 довчали саме з Base Llama-3.1-8B, вийде пара слов'янська + японська на тій самій базі.

## 3. Qwen3-8B-Base — FR / DE (обидві з однієї бази, повний SFT ~10 млрд токенів)

База в обох картках: `Qwen/Qwen3-8B-Base`; HF HEAD `49e3418fbbbca6ecbdf9608b4d22e5a407081db4`; ліцензія Apache-2.0;
8.19B параметрів (HF safetensors total 8,190,735,360).

| | Qwen3-8B-FR | Qwen3-8B-DE |
|---|---|---|
| Картка | https://huggingface.co/lightonai/Qwen3-8B-FR | https://huggingface.co/lightonai/Qwen3-8B-DE |
| Коміт репо | `a53d601e18842b62bd43b3718cf3900ba2d7bbf6` | `fe14e4e54a5ad6dafbbbaed05b8ec4418097af6f` |
| Мова | французька | німецька |
| Обсяг | Full SFT ~10 млрд токенів, 2 епохи (картка; дані Dolci-Think-SFT-32B-Multilingual, ODC-BY-1.0) | те саме, німецький split |
| Ліцензія | Apache-2.0 | Apache-2.0 |

Не слов'янська, але це чиста пара «та сама відкрита база, той самий рецепт, дві мови» на родині Qwen3 (не Gemma/Mistral/Llama-2).
Бонус: у тій самій серії є `lightonai/Qwen3-8B-ES` (`17ce2696e7c9f0777e31fc91a19e09a00832c84f`, те саме).

## 4. Qwen3-8B-Base — FR / ES (CPT HiTZ) та FR / африканські мови (CPT McGill)

- `HiTZ/es_Qwen3-8B-Base` — https://huggingface.co/HiTZ/es_Qwen3-8B-Base, коміт `41a134347b3a40305c0f8500f56d72767aebb7ce`;
  база `Qwen/Qwen3-8B-Base`; іспанська; Apache-2.0; 8.19B; картка: further pretrained на ~3.5 млрд іспанських токенів
  (+0.3 млрд англійських), CulturaX, seq 8196, 32 nodes × 4 A100. Пара з Qwen3-8B-FR: та сама база, але різний рецепт
  (SFT ~10B vs CPT ~3.5B) — застереження для «контрольованої» пари.
- `McGill-NLP/AfriqueQwen-8B` — https://huggingface.co/McGill-NLP/AfriqueQwen-8B, коміт `c78c273dbeceab4c6c86b887f64e630d8b92fdaf`;
  база `Qwen/Qwen3-8B-Base`; 20 африканських мов (+ en/fr/pt/ar високоресурсні); CC-BY-4.0; 8.19B;
  картка: CPT ~26 млрд токенів (22.8B африканські, 1B code, 1B math, 0.3B synthetic), 64×H100.
  Це не одна мова, а 20-мовна адаптація; з FR/DE/ES можна порівнювати лише як багатомовну модель.

## 5. Qwen3-8B-Base — NiuTrans LMT-60 (60 мов, зокрема слов'янські) — багатомовна, не одна мова

- https://huggingface.co/NiuTrans/LMT-60-8B-Base, коміт `e01cd6e4a180224f83e2e5b679b887555d3b62e8`;
  база `Qwen/Qwen3-8B-Base`; Apache-2.0; 8.19B; мови включають pl, bg, cs, sk, uk, ru, hr, sl, sr, el, be, mk та інші (60).
  Картка в відкритому фрагменті не наводить точного обсягу CPT-токенів (треба відкрити повнішу секцію/папір).
  Може бути джерелом слов'янської сторони пари на Qwen3-8B-Base, але це багатомовна адаптація, а не один мовний спеціаліст.

## 6. Qwen3-8B-Base — Qwen3-Swallow-8B-CPT-v0.2 (JA) — база в картці не названа точно

- https://huggingface.co/tokyotech-llm/Qwen3-Swallow-8B-CPT-v0.2, коміт `95c7dae19b632152dcf058df2f7b1a69fc79e36f`;
  Apache-2.0; 8.19B; мови en/ja; картка: CPT 209.7 млрд токенів, 32K контекст, Megatron-LM.
  Картка каже лише «based on the Qwen3» і не вказує, чи це `Qwen3-8B-Base` чи пост-тренована `Qwen3-8B`, і не фіксує ревізію.
  Потенційно пара з FR/DE/ES/AfriqueQwen на Qwen3-8B-Base після підтвердження бази.

## 7. Qwen2.5-7B — Sailor2-8B (SEA) / RuadaptQwen2.5-7B-Lite-Beta (RU) — пара нечиста

- `sail/Sailor2-8B` — https://huggingface.co/sail/Sailor2-8B, коміт `fb9e3b997bd6d39172e247f85eacbf77e5919bd3`;
  база `Qwen/Qwen2.5-7B`; 15 мов Південно-Східної Азії (+en/zh); Apache-2.0; ~8.55B;
  картка: continually pre-trained on 500 млрд токенів, розширено з Qwen2.5-7B.
- `RefalMachine/RuadaptQwen2.5-7B-Lite-Beta` — https://huggingface.co/RefalMachine/RuadaptQwen2.5-7B-Lite-Beta,
  коміт `fcec401795df4ab110c636fbcb8c6739681e7164`; у metadata `base_model` вказано і `Qwen/Qwen2.5-7B`, і `t-tech/T-lite-it-1.0`,
  але текст картки каже «адаптація моделі T-lite-it-1.0», зі заміною токенізатора і continued pretraining; обсяг токенів не вказано;
  Apache-2.0; 7.57B. Тобто це не пряма пара від Qwen2.5-7B (похідна база + інший словник); як п'ята пара не годиться без перевірки.

## 8. Що перевірено й відкинуто

- `tokyotech-llm/Llama-3.1-Swallow-8B-v0.5`: база явно `meta-llama/Llama-3.1-8B-Instruct` (не Base, як у PLLuM/Krikri),
  ліцензії Llama 3.3 + Gemma Terms; тому не та сама база.
- `RefalMachine/RuadaptQwen3-8B-Hybrid`: база `Qwen/Qwen3-8B` (не `Qwen3-8B-Base`), замінений токенізатор; іншої мовної
  адаптації з тієї самої `Qwen/Qwen3-8B` у знайдених картках немає.
- `abeja/ABEJA-Qwen2.5-7b-Japanese-v0.1`: база `Qwen/Qwen2.5-7B-Instruct`, не `Qwen2.5-7B`.
- Родини Gemma, Mistral, Llama-2 (MamayLM/BgGPT, Bielik/LeoLM, Qwen? ні) не включалися за умовою задачі.
- Картки Gemma/Mistral-адаптацій (`INSAIT-Institute/...`, `CYFRAGOVPL/...` на Mistral) не є кандидатами за родиною.

## Висновок

Єдина перевірена пара «слов'янська + інша мова» на одній відкритій базі поза Gemma/Mistral/Llama-2 — це **PLLuM-8B-base (PL) /
Krikri-8B-Base (EL) на Llama-3.1-8B** (уже D-A20). Ще одна потенційна слов'янська + японська пара — PLLuM/Krikri + Swallow v0.1 —
потребує підтвердження, що Swallow v0.1 довчали з Base Llama-3.1-8B. Чисті додаткові пари на **Qwen3-8B-Base**:
Qwen3-8B-FR / Qwen3-8B-DE (обидві lightonai, SFT ~10B токенів), Qwen3-8B-FR / HiTZ es_Qwen3-8B-Base (CPT ~3.5B);
вони не слов'янські, але дають нову родину (Qwen3) і ту саму відкриту базу.
