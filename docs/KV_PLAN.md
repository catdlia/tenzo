# `tenzo.kv.plan`: KV-cache bits per layer, and whether they are worth it

Some models lose most of their quality to a few layers of the compressed KV cache; giving those layers more bits and the rest fewer costs no memory. In other
models the damage is spread evenly and there is nothing to gain. This tool measures your model on your texts, tells you which case it is, and writes a plan for llama.cpp.

## Use

```
git clone https://github.com/catdlia/tenzo.git && cd tenzo && pip install -e .
python -m tenzo.kv.plan --model Qwen/Qwen3-0.6B-Base --text en=en.txt --text uk=uk.txt --text tr=tr.txt --out plan_dir
```

Texts are plain UTF-8, about 5000 tokens each with three languages. The tool compresses one layer at a time, prints `FORECAST` (will a plan help?), writes
`plan_dir/llama.plan`, then runs the plan and the uniform q5_0 cache of the same size on windows it has not used (`CHECK`). Add `--device cuda` if you have a GPU.

**Calibrate on several languages.** Windows take them in turn, so more languages cost no more time. In five of five models (four Slavic test languages, 5 bits,
simulator) a mixture without the test language beat a plan from English, by about 8 % of KL, and matched a plan from the test language itself.

## Run the plan in llama.cpp

Stock llama.cpp has one cache type for all layers. Our patch adds a plan file (`<layer> <type of K> <type of V>` per line):

```
git clone https://github.com/ggml-org/llama.cpp.git && git -C llama.cpp checkout 7b923e60af99239b876f33c192b736623ab573cf
git -C llama.cpp apply ../results/2026-12-22_fix/engine/kv_plan.patch
cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build llama.cpp/build --target llama-server -j
LLAMA_KV_PLAN=plan_dir/llama.plan llama.cpp/build/bin/llama-server -m MODEL.gguf -c 8192 -fa on -ctk q8_0 -ctv q8_0 -lv 4
```

The log must say `per-layer cache types from ...`. Since the llama.cpp change "logs: reduce" (May 2026) the library's info logs are hidden at the default verbosity; `-lv 4` shows them, in CUDA builds too. For CUDA add `-DGGML_CUDA=ON -DGGML_CUDA_FA_ALL_QUANTS=ON`. Without `LLAMA_KV_PLAN` the cache is the stock one.

Verified 24.12.2026, commit `7e05dd27`, from an empty directory on Qwen3-0.6B-Base, CPU (Kaggle, 2 threads): the commands of this page as written, the tool 17855 s, the whole check 18609 s; llama.cpp 1.2.0 (7b923e60) printed `per-layer cache types from plan_dir/llama.plan (28 layers)`, the cache was 308 MiB as planned, and the completion was sensible (artifacts in `results/2026-12-22_fix/tool_check`). The second run: the first failed because the check assumed the port 8080 - llama.cpp listens on 9931 since #30159 - and the info logs were hidden; `c59ba630` fixed both.

## When it will not help

EuroLLM-1.7B, from sensitivities stored in this repository (no model needed):

```
python -m tenzo.kv.plan --langs en --sens results/2026-12-22_fix/data/eurollm-1.7b --out plan_eurollm
FORECAST: a plan will hardly help this model (1% less KL than uniform q5_0). Use the uniform cache.
```

That is what happened: inside llama.cpp the plan was no better than q5_0 (ln KL +0.06 [-0.02, 0.15] Ukrainian, +0.01 [-0.08, 0.09] Polish; plus is worse).
Gemma-2-2B gained nothing either (5 bits, simulator), and there a plan from English was slightly worse than uniform. With the same command Qwen3-0.6B gets a forecast of 80 % (86 % with the NTREX texts of the verification run), and
inside llama.cpp its plan had 5 to 9 times less KL than q5_0 (four languages, one corpus).

## Limits

- The forecast adds up single layers. It ranked six models correctly at 5 bits, but the 10 % limit was set after the first four of them.
- Below 5 bits (`--target sim` only) the sum often fails. llama.cpp has no cache type below 4.5 bits, and such budgets are refused.
- KL to the uncompressed model is not answer quality, and `CHECK` runs in our simulator, not in llama.cpp.
- Windows are 512 tokens; longer contexts were not measured. Measuring needs this repository, not only the installed package.
