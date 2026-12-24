# Додаток «Метод»: як повторити вимір

Відповіді на 28 питань із `AMBIGUITIES.md` агента critic. Звірено з кодом гілки bits (`scripts/bits_measure.py`, `scripts/bits_support.py`, `python/tenzo/kv/`), 22 грудня. Таблиця англійською, щоб перенести в LaTeX; це факти, а не готова проза. В дужках номер питання.

| Item | Choice |
|---|---|
| **Data** | |
| Windows (9) | NTREX-128, 32 windows, same sentence numbers in all languages. One window per document, documents in file order; first sentences until the English text has at least 850 characters; sentences stripped and joined with one space; shorter documents skipped; **the 24 documents of our earlier test are excluded** (list: `results/2026-11-24-b_agent2/H4/ntrex_meta.json`); no truncation |
| Tokens (9, 19) | ids and their SHA-256 are released if the licence permits, otherwise hashes and the script; no end token is added, the last id is text |
| Models (9) | revision hash of every checkpoint in the model table |
| Scored positions (18) | predictions of text tokens 2 to n; the prediction from the start token alone is not scored |
| **Cache** | |
| Where (10) | keys and values after rotary embedding, after QK-norm where the model has one; queries unchanged |
| Which positions (1, 5) | every position a query sees: the start token and the current token too |
| Error build-up (6) | one forward pass; keys and values of a layer come from hidden states already changed in the layers below |
| Heads (11) | stored heads, before repetition for grouped-query attention |
| Rotation (2, 4) | x -> xH, H = S diag(s) / sqrt(d), S the Sylvester Hadamard matrix, d the head dimension. The signs s stand **after** S: they flip already mixed channels and do not change the mixing. One H for all layers and heads, for keys and values; inverse rotation after quantization |
| Signs (3) | torch CPU generator, seed 0, `randint(0, 2, (d,)) * 2 - 1`; the sign vectors are given as files |
| Groups (12) | 32 consecutive rotated channels of one head and one token |
| Grid (13, 14, 16) | L points including both ends: step = (max - min)/(L - 1), at least 1e-8; min + round((x - min)/step) * step; round half to even; the minimum is a float, zero need not be on the grid |
| Scale and minimum (15) | kept in fp32; counted as two fp16 numbers per group (1 bit per element) in memory figures only |
| Levels | 8, 11, 16, 23, 32, 64; bits = log2 L. The six models measured before the second study (EuroLLM, Gemma-3-4B, Llama-3.2-3B, OLMo-2, Qwen3, SmolLM3) lack L = 64 for German, Czech, Polish and Ukrainian, and L = 11 for Ukrainian and (except OLMo-2) German |
| **Arithmetic** | |
| Precision (17, 23) | rotation, quantizer, attention softmax and hidden states in fp32; log-softmax, KL and sums in fp64. Weights stored as bf16 and cast to fp32 for each product; OLMo-2, TinyLlama and Qra fully in fp32 |
| Attention (24) | explicit softmax with a causal mask, no dropout; checked against the library's eager attention |
| Batch (25) | all schemes of a window are rows of one batch, up to 18; row 0 is the unquantized model |
| **From KL to bits** | |
| Pooling (7) | sum of KL over all scored positions of all windows, divided by their number; the logarithm is taken after that |
| Target (20, 22) | the measured English value at L = 16, used directly |
| Curve (8) | log KL against log2 L, linear between neighbouring levels, only the common levels listed above |
| Crossing (21) | the last crossing from above. Outside the measured range the end segment is continued and the cell is flagged; the surcharge is clipped to [-1, 2] |
| Surcharge | bits of the language minus 4. Same text: the English target is multiplied by the ratio of scored tokens, English to the language |
| Rotations used | surcharge tables, D1, D2, D6 and both figures: rotation 0 only. Pool of B1 (Ukrainian +0.116 [-0.04, +0.30], thirteen models, undetermined): English and Ukrainian are means over three sign vectors, seeds 0, 1, 2, in six models; the six models of the big branch (Gemma-3-12B, Qwen3-8B, Qwen3-14B, the Gemma-2-9B trio) and Llama-3.1-8B and the other languages as far as measured use rotation 0 |
| Intervals | 10,000 bootstrap draws: families, then windows (the same windows for all models and languages) for means; 2,000 draws for regressions. **Exception: the whiskers of Figure 1 resample families only** |
| **Other quantities** | |
| Error of K, V (26) | squared norm of the error over squared norm of the row's own K (or V), summed over heads and channels for one token; plain mean over layers; start token excluded. The reference is the row's own K, already changed by lower layers, so this is the rounding error added at each layer, not the drift from the unquantized cache |
| Changed top choice (27) | argmax of the quantized against the unquantized logits |
| Logarithms (28) | NLL and KL in nats; surcharge in bits |

## Що сказати про обертання

- Seeds 1 і 2 це **не нові обертання**: міняються лише знаки каналів, уже змішаних матрицею. Похибки таких повторів корелюють на 0.17 (перевірка bits на штучних даних; critic отримав 0.18).
- Тому середнє трьох прибирає менше шуму, ніж три незалежні. Числа не хибні, але «три незалежні обертання» писати не можна. Писати: three sign vectors of one Hadamard rotation.
- Справжні повтори (`--rot-pre`, знаки перед матрицею) уже рахує cloud. У пул B1 вони не входять.

## Повторення і розкид

- Незалежна реалізація за тими самими знаками: OLMo-2-1B і EuroLLM-1.7B, UK і PL, усі чотири доплати збіглись до 0.005 біта (critic, правило записано до даних). Не перевірено: інші архітектури й моделі з великою доплатою.
- З іншими знаками доплата тієї ж моделі менша на 0.12 (UK) і 0.09 (PL). Додати до обмежень: інтервали не охоплюють вибору знаків; між обертаннями 0, 1, 2 це близько 0.03 біта (шість моделей, трохи занижено), з незалежними знаками в OLMo-2-1B до 0.12, в EuroLLM-1.7B до 0.06. Обидва зсуви вниз; дві моделі, систематичність не встановлено.

## Не перевірено

- Файли знаків для d = 64, 128 і 256: `replication/signs_*.json` гілки critic, звірені там зі `schemes.hadamard`.
- Чи можна випустити ids, вирішує власник (ліцензія NTREX, `DATA_LICENSES.md`).

## Таблиця відхилень і змін (зміст для додатка; у подачі без комітів і гілок)

| Коли | Правило було | Що сталося | Що це означає для читача |
|---|---|---|---|
| 22.12 | головна думка: доплата за однаковий текст у кеші | D-A6 (ваги) підтверджено 23.12 о 02:25 | головна думка розширена на ваги **після** перегляду D-A6 |
| 23.12, 03:19 | загальна форма лише після N2 | форму обрано раніше, N2 узгоджено о 13:40 | умову виконано із запізненням |
| 23.12, 03:18 | правило 8 сторінок Б1-Б4 | прийнято о 13:57, до чисел D-A7; Л4 вже було не виконано | одна з двох гілок Б3 на той час уже закрита |
| 23.12 | Л4 «зберігає 80 %» не казало, як зводити мови | суворе читання записано після першої моделі | м'якше читання дало б «виконано» (0.84), суворе «не виконано» |
| 23.12, 13:42 | прогноз C8 до вимірів | для Granite зроблено після виміру, до відкриття файлів | справді наперед лише Gemma-2 |
| 23.12, 13:45 | гейт між картами 0.03 біта (моделі 10-14 млрд) | вийшло 0.032, міряли далі; пізніше на 9B між картами знайдено до 0.11 | числа з різних карт в одному порівнянні не ставити |
| 22.12 | прогноз доплати з NLL | не справдився на шести моделях | подати як невдачу |
| 23.12, 17:33 | порядок опор: доплата, ваги й кеш, «брати» | запропоновано поставити навчання мови першим | зроблено після того, як побачено D2 і «братів» 9B; старий поріг 0.25 біта для цієї думки не виконано (0.138) |
| 23.12, 19:36 | D-A7: гейти, повтор лише за названої помилки | Granite дала не число в одному вікні (переповнення fp16); повтор у fp32 пройшов | у вердикті повтор, обидва запуски показати; доплати Q4_K_M зсунулись до 0.006 біта |
| 23.12, 22:20 | головний формат D-A7: Q4_K_M, обрано до даних | підтверджено лише для нього; для Q8_0, Q6_K, Q5_K_M і Q2_K правило не дало б «підтверджено» | назвати всі шість форматів |
