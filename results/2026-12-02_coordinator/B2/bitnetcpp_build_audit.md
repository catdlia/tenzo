# B2: why does bitnet.cpp decode slower than Tenzo on the i3-1215U? (coordinator, 2026-12-02)

Desk audit of existing records; nothing was built or run. Question from the 2026-11-26 B1 run: Tenzo int8_fused decodes at 24.50 tok/s (pp128), bitnet.cpp at 14.86 (KV q8_0) / 14.73 (KV f16). Is the valid bitnet.cpp build sub-optimal, or is the gap real?

## 1. The valid build follows the official recipe

Source: `results/2026-11-20_overnight/bitnet_ref.md`.

- Tree: `microsoft/BitNet@c17d1c5` + llama.cpp `5eb47b7` (Eddie-Wang1120 merge-dev), in `~/tenzo-refs/BitNet`.
- Codegen: `utils/codegen_tl2.py --model bitnet_b1_58-3B --BM 160,320,320 --BK 96,96,96 --bm 32,32,32`. This is the `setup_env.py` recipe for BitNet-b1.58-2B-4T on x86_64.
- Configure: `cmake -B build -DBITNET_X86_TL2=ON -DCMAKE_BUILD_TYPE=Release` with clang 21.1.8 in the dev container. `setup_env.py` passes `-DBITNET_X86_TL2=ON` on every x86_64 build, and llama.cpp builds with `GGML_NATIVE=ON` by default (`-march=native`, so AVX2 and AVX-VNNI on this CPU).
- Correctness: PPL 19.059 EN / 141.8 UK, within the CI of the fp32 golden; greedy output identical to HF.
- Still to record, by reading `~/tenzo-refs/BitNet/build/CMakeCache.txt`, which is outside the connected folder:
  - `GGML_NATIVE`, `GGML_AVX2` and `GGML_AVX_VNNI`;
  - `CMAKE_C_FLAGS`;
  - the `system_info` line of one `llama-bench` run.

The old tree (`BitNet/`, PPL 102) is not a speed reference. It is upstream HEAD with a different llama.cpp fork and host clang 23, built with `BITNET_X86_TL2=OFF` (its `CMakeCache.txt`), and it computes a different model. Its higher throughput on 18.11 (pg@128 29.1) therefore says nothing about bitnet.cpp.

## 2. Most of the decode gap is bytes per token

Tensor types read from the GGUF header (`BitNet/models/BitNet-b1.58-2B-4T/ggml-model-i2_s.gguf`):
- 210 linear weights are `I2_S` (type 36);
- `token_embd.weight` [2560 × 128256] is **F16** (type 1);
- there is no separate `output.weight`, so the tied LM head reads the F16 embedding matrix on every decode step.

Bytes streamed per decoded token (weights only; the KV cache is < 1% at these lengths):

| Engine | Ternary linears (2.084 B params) | Tied embedding / LM head (328 M params) | Total |
|---|---|---|---|
| bitnet.cpp i2_s | 521 MB (2 bit) | 657 MB (F16) | 1.18 GB |
| Tenzo int8_fused | 521 MB (I2_S, 2 bit) | 328 MB (INT8 + row scales) | 0.85 GB |

- Ratio of bytes per token: 1.39.
- Observed decode ratio: 24.50 / 14.86 = 1.65.
- Implied effective bandwidth: bitnet.cpp 14.86 × 1.18 = 17.5 GB/s; Tenzo 24.50 × 0.85 = 20.8 GB/s.

So about 1.39× of the 1.65× comes from storing the LM head in INT8 instead of F16. The remaining ~1.19× is runtime or kernel efficiency at the same memory traffic.

The INT8 head is a deliberate Tenzo design choice with a measured cost: +0.3% PPL against the fp32 golden, gate v2 at 6/7 on cos (CONTEXT §3, T02). With `TENZO_EXPERIMENT_FP32_LM=1` the gap closes to within the CI.

The prefill comparison is unaffected: bitnet.cpp's batched prefill (53–54 tok/s at pp128) and Tenzo `--prefill batched` (54.2) are at parity.

## 3. Verdict and wording

Verdict (a): the build is the official recipe and computes the right model, so the comparison is fair as a comparison of shipped configurations. It is not like-for-like on the LM head.

Allowed wording:

> On a 2-P-core i3-1215U (4 threads, powersave), Tenzo decodes BitNet b1.58 2B4T at 24.5 tok/s versus 14.9 tok/s for bitnet.cpp's released i2_s model. About 1.4× of this 1.65× comes from Tenzo's INT8 LM head (0.85 vs 1.18 GB read per token, +0.3% PPL); prefill is at parity (~54 tok/s).

Not allowed: "Tenzo's kernels are 1.65× faster than bitnet.cpp".

## 4. Optional like-for-like row (next night, agent)

Re-quantize only the embedding of the bitnet.cpp model to Q8_0 and add one B1 item:
- try `llama-quantize --allow-requantize --token-embedding-type q8_0 ggml-model-i2_s.gguf ggml-model-i2_s-embq8.gguf I2_S`;
- if the old fork refuses to requantize I2_S tensors, do not convert from f32 (the f32 GGUF would need ~10 GB of disk) — report "not possible in this fork" instead;
- check the new file's PPL on EN4 against `bitnet_ref.md` before measuring speed.

If this works, the residual gap (~1.19× expected) is the kernel and runtime comparison.

## 5. Laptop check (2026-12-17)

Read-only verification of `~/tenzo-refs/BitNet/build/CMakeCache.txt`, `compile_commands.json`, `libggml.so`/`libllama.so`, and metadata-only `llama-bench` (`-t 4 -p 0 -n 8 -r 1`, no speed numbers recorded per `D7`).

- **CMakeCache.txt flags (`~/tenzo-refs/BitNet/build/CMakeCache.txt`):**
  - `BITNET_X86_TL2:BOOL=ON`, `BITNET_ARM_TL1:BOOL=OFF`
  - `CMAKE_BUILD_TYPE:STRING=Release`
  - `CMAKE_C_COMPILER:FILEPATH=/usr/lib/llvm-21/bin/clang`, `CMAKE_CXX_COMPILER:FILEPATH=/usr/lib/llvm-21/bin/clang++`
  - `CMAKE_C_FLAGS:STRING=` (empty), `CMAKE_C_FLAGS_RELEASE:STRING=-O3 -DNDEBUG`, `CMAKE_CXX_FLAGS:STRING=` (empty), `CMAKE_CXX_FLAGS_RELEASE:STRING=-O3 -DNDEBUG`
  - `GGML_NATIVE:BOOL=ON`
  - `GGML_AVX:BOOL=OFF`, `GGML_AVX2:BOOL=OFF`, `GGML_F16C:BOOL=OFF`, `GGML_FMA:BOOL=OFF`, `GGML_AVX512:BOOL=OFF`, `GGML_AVX512_BF16:BOOL=OFF`, `GGML_AVX512_VBMI:BOOL=OFF`, `GGML_AVX512_VNNI:BOOL=OFF`
  - `GGML_AVX_VNNI`: not present in `CMakeCache.txt` (this `ggml` fork has no separate `GGML_AVX_VNNI` option).
- **Why `GGML_AVX*` booleans are `OFF` when `GGML_NATIVE=ON`:** `~/tenzo-refs/BitNet/3rdparty/llama.cpp/ggml/CMakeLists.txt` (lines 88–103) sets `INS_ENB=OFF` whenever `GGML_NATIVE=ON`, passing `-march=native` directly instead of individual `-mavx2`/`-mfma`/`-mf16c` flags. `~/tenzo-refs/BitNet/build/compile_commands.json` confirms all translation units (`ggml.c`, `ggml-bitnet-mad.cpp`, `ggml-bitnet-lut.cpp`, etc.) were compiled with `-DGGML_BITNET_X86_TL2 -O3 -DNDEBUG -march=native -fopenmp=libomp`. Inside the dev container, `clang -march=native -dM -E` defines `__AVX__=1`, `__AVX2__=1`, `__AVXVNNI__=1`, `__F16C__=1`, `__FMA__=1`, and `objdump -d libggml.so` confirms `258` `vpdpbusd` (AVX-VNNI) and `4411` `vfmadd*` instructions in the built binary.
- **`llama-bench -t 4 -p 0 -n 8 -r 1` & `llama_print_system_info()` metadata:**
  - `llama-bench` (`-o json` / `-v`) in this fork reports `cpu_info: "12th Gen Intel(R) Core(TM) i3-1215U"`, `model_type: "bitnet-b1.58 2B I2_S - 2 bpw ternary"`, `model_size: 1836120640`, `model_n_params: 2741155840`, `n_threads: 4`, `blas: false`, `cuda: false`, `vulkan: false`, `build: unknown (0)` (`llama-bench` itself does not invoke `llama_print_system_info()`).
  - Querying `llama_print_system_info()` directly from the built `~/tenzo-refs/BitNet/build/3rdparty/llama.cpp/src/libllama.so` in the dev container yields:
    `AVX = 1 | AVX_VNNI = 1 | AVX2 = 1 | AVX512 = 0 | AVX512_VBMI = 0 | AVX512_VNNI = 0 | AVX512_BF16 = 0 | FMA = 1 | NEON = 0 | SVE = 0 | ARM_FMA = 0 | F16C = 1 | FP16_VA = 0 | RISCV_VECT = 0 | WASM_SIMD = 0 | BLAS = 0 | SSE3 = 1 | SSSE3 = 1 | VSX = 0 | MATMUL_INT8 = 0 | LLAMAFILE = 1 |`
- **Optimality verdict:** Build flags are **optimal** for Intel Core i3-1215U (`BITNET_X86_TL2=ON`, `-O3 -DNDEBUG`, `-march=native` enabling `AVX2`, `AVX_VNNI`, `FMA`, `F16C`, `SSE3`, `SSSE3`, `LLAMAFILE`; AVX-512 is unsupported on Alder Lake i3-1215U). Nothing was rebuilt.
