# D-A17: чим leolm-llama2-7b відрізняється конфігом від llama-2-7b / qra-7b

30.12.2026, CPU, відповідь на лист core `ds_core_51.txt`. Конфіги прочитано з HF на закріплених ревізіях
`bits_measure.MODELS` (transformers 5.14.1 `AutoConfig`):

| Поле | llama-2-7b | qra-7b | leolm-llama2-7b |
|---|---|---|---|
| repo / revision | `NousResearch/Llama-2-7b-hf` @ `8efe6c9b` | `OPI-PG/Qra-7b` @ `638ecc88` | `LeoLM/leo-hessianai-7b` @ `88c5ac07` |
| model_type / layers / hidden | llama / 32 / 4096 | llama / 32 / 4096 | llama / 32 / 4096 |
| heads (q / kv), head_dim | 32 / 32, 128 | 32 / 32, 128 | 32 / 32, 128 |
| `rope_scaling` | `null` (`rope_type=default`) | `null` (`rope_type=default`) | `{"type":"linear","factor":2.0}` (`rope_type=linear`) |
| `rope_theta` | default 10000.0 | 10000.0 | default 10000.0 |
| `max_position_embeddings` | 4096 | 4096 | 8192 |
| `torch_dtype` у config | float16 | bfloat16 | float16 |
| `rms_norm_eps` | 1e-5 | 1e-5 | 1e-5 |
| `tie_word_embeddings` | false | false | false |
| `auto_map` | немає | немає | `modeling_flash_llama.LlamaForCausalLM` |

## Чи може це змінити post-RoPE K/V лише в одному шляху

**Ні.** Жодне з полів не читається в `bits_measure.MainHook._u` чи `generate.UQuantizer._q`: обидва
отримують уже готові post-RoPE `K`/`V` з одного й того самого `HFRunner`/`LlamaForCausalLM`.

- `rope_scaling=linear, factor=2.0` у transformers 5.14.1 множить `inv_freq` на `1/2`
  (еквівалентно половині позицій) — це змінює `cos/sin` і post-RoPE K/V **в обох шляхах однаково**.
  `LlamaRotaryEmbedding.forward` викликається з тими самими `position_ids` до `past_key_values.update`
  і до `attention_forward`; `dynamic_rope_update` для `rope_type="linear"` нічого не перераховує
  (гілки лише для `dynamic`/`longrope`).
- `max_position_embeddings=8192` проти 4096 лише задає початкові `max_seq_len_cached`/`original_max_seq_len`;
  для статичного `linear` RoPE це не змінює частот під час forward і не залежить від наявності кешу.
- `torch_dtype` у config не діє: `HFRunner` явно передає `dtype=load_dtype`; для `legacy32` усі три моделі
  завантажуються в bf16 і проходять однаковий `_upcast_non_linear` / fp32-cast Linear. Це не шлях-залежне поле.
- `rms_norm_eps` (1e-5) і `tie_word_embeddings=false` однакові в усіх трьох.
- `auto_map` у leolm веде на `modeling_flash_llama.LlamaForCausalLM`, але `HFRunner` не передає
  `trust_remote_code`; у будь-якому разі обидва шляхи використовують ту саму завантажену модель.
- `rope_theta` у leolm відсутній у config і стандартизується в 10000.0, як у решти; іншого значення немає.

**Висновок:** конфіг leolm (усі перелічені поля) не може дати різні post-RoPE K/V між `use_cache=False`
і кешем. Він може змінити розподіл K/V і тим самим чутливість до округлення u16/u8, але не вибіркову
поведінку одного шляху. Оскільки `fp_prefill` у leolm побітово однаковий, будь-яка різниця далі вже
входить у квантизацію/виконання cache-шляху, а не в RoPE/config.

## Принагідне уточнення до чисел

У `gatesl2_2259e6a4/preflight.json` @ `6042ac0c` для `leolm-llama2-7b` u16 `pooled_rel = +0.150393`
(+15.04 %), але з 16 підказок **15** мають rel > +5 % (від +15.5 % до +18.4 %), одна (i=7) — −12.67 %;
тобто не всі 16/16 > 5 %. За знаком: 15 позитивних, 1 негативна.
