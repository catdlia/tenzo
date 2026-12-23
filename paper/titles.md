# Назви для трьох кінців

> **23.12, 22:27: D-A7 підтверджено, назву можна вибирати;** складники в `outline_8.md`.
>
> **23.12, 03:19: обрано форму Б «стиснення», назву не закріплено до D-A7.** Рядок В нижче застарів: «The Same Perturbation» обіцяє більше, ніж міряно. «Paying Back the Language Surcharge» теж не підтверджено. Чернетка: *Same Text, Higher Price: Compressing Weights and Cache across Languages*.

22 грудня, 18:05, до чисел fix, iso, N2-N4, D-A6 і нових пар. Вибирає власник. Назви в `outline_D.md` про адаптацію: о 19:55 D2 на NTREX виконано, тож вони знову можливі, але я їх не раджу, бо в одній парі з п'яти спаду немає.

| Кінець | Назва | Що має бути правдою |
|---|---|---|
| **А. Лише закономірність** | **Same Text, More Cache Bits: Seven Languages against English** (раджу) | доплата за однаковий текст; уже є |
| | How Many Cache Bits Does a Language Need? A Parallel-Text Measurement | те саме |
| | More Tokens, and More Bits per Token: Quantized KV Caches across Languages | частина «понад токени» вища за нуль: у середньому так, для грецької ні |
| **Б. Закономірність і ліки** | **Tuned on English, Used in Slavic Languages: Layer-Wise Bits for the KV Cache** (раджу) | план кращий за `uni`, `split` і `R`. Годиться і якщо англійського плану досить, і якщо ні |
| | Does an English Bit Plan Work for Slavic Languages? KV-Cache Quantization by Layer | те саме; потрібна ясна відповідь M2, не «невизначено» |
| | Paying Back the Language Surcharge: Layer-Wise KV-Cache Quantization | Л3: план повертає доплату за токен |
| **В. Загальна закономірність** | **Not Only the Cache: The Same Perturbation Costs More in Some Languages** (раджу) | однаковий шум дає нахил **і** підтверджено на вагах |
| | Same Error, Larger Loss: Quantization and the Languages a Model Knows Less | те саме; анотація мусить одразу сказати умову про токени |
| | Equal Noise, Unequal Languages: What Quantization Costs beyond English | те саме. **Не брати:** надто схожа на «Equal Tokens, Unequal Losses», найближчу роботу |

- Слово Slavic у варіантах А і В потрібне хіба що для майстерні: дані про сім мов, чотири з них слов'янські. У Б його вжито, бо перенесення перевіряють і на них; є ще німецька, турецька й грецька.
- Анотація в кожному варіанті каже: модельований кеш, моделі 1-4 млрд параметрів, за винятком чисел із рушія.
- Немає в жодній назві: why, first, undeclared, adaptation, law.
