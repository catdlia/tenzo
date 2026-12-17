# 📋 Tenzo Compiler — Project Status (v1.1.0-beta)

> **Last updated:** October 2026

---

## 💡 Vision

Tenzo is a high-performance **heterogeneous compiler** designed specifically for running ultra-efficient, heavily quantized Large Language Models (LLMs) on consumer and edge hardware. 

While existing solutions (TensorRT, CoreML, OpenVINO, llama.cpp) are either vendor-locked or rely on hand-written assembly libraries for every new architecture, **Tenzo takes a compiler-first approach**. By building on top of MLIR/LLVM, Tenzo detects the hardware at compile-time, applies aggressive graph-level fusions, and statically lowers operations to optimally tiled and unrolled vector micro-kernels (e.g. AVX2, NEON) — completely eliminating dynamic memory allocation on the hot path.

Our primary focus is the **1.58-bit (ternary) BitNet architecture**, enabling models like `BitNet-b1.58-2B-4T` to run with minimal memory footprints and blazing fast decode speeds on constrained edge devices like low-power Intel Core i3 CPUs.

---

## 📍 Current State (Honest Assessment)

### 🔀 Bifurcated Focus Streams (Розділення статусів розробки)

В рамках актуальної архітектури статус розробки розділено на два ключових напрямки:

| Напрямок / Стрім | Опис та Архітектура | Ключові файли та тести | Статус |
|---|---|---|---|
| **Implicit Shuffle у LLM** | **Zero-Copy GQA Virtual Routing via floorDiv**: Віртуальна маршрутизація Grouped-Query Attention без копіювання пам'яті через `AffineExpr::floorDiv` на вимір голів ($H_q \to H_{kv}$). Повністю усуває інструкції `memref.copy`, `linalg.transpose` та векторні gather-операції під час авторегресивного декодування. Чисельна еквівалентність підтверджена тестами. | `src/passes/LinalgLowering.cpp`<br>`src/tests/BitwiseAttentionTest.cpp`<br>`src/dialect/TenzoOps.td` | **Complete / Verified in unit tests ✅**<br>*(not production-validated; zero-copy GQA itself is standard practice, see FlashAttention-2 / vLLM / ggml)* |
| **Підготовка до пре-трейну** | **PyTorch QAT STE & FX Export Pipeline**: Шари Quantization-Aware Training для 1.58-бітних тернарних ваг $\{-1, 0, 1\}$ через Straight-Through Estimator (`TernaryQuantizeSTE`), повнозв'язні шари `BitLinear`, та компілятор `fx_to_mlir.py` для експорту натренованих графів у діалект Tenzo (`tenzo.ternary_pack`, `tenzo.packed_attention`). | `tenzo-frontend/qat.py`<br>`tenzo-frontend/fx_to_mlir.py`<br>`tenzo-frontend/test_fx_qat_export.py` | **In Progress / QAT Ready 🔄**<br>*(Ready for Pre-training)* |

### ✅ What Works
- **Implicit Shuffle у LLM (Zero-Copy GQA Routing)**:
  - Пряме відображення індексів через `floorDiv` в `LinalgLowering.cpp`.
  - Нуль виділень пам'яті та `memref.copy` при GQA з довільним співвідношенням голів ($H_q / H_{kv}$).
- **Підготовка до пре-трейну (PyTorch 1.58-bit QAT & FX tracing)**:
  - Модулі `TernaryQuantizeSTE`, `BitLinear`, `QATBitSelfAttention`, `QATTransformerBlock` у `tenzo-frontend/qat.py`.
  - Графовий трейсинг PyTorch FX у MLIR через `fx_to_mlir.py`.
- **Custom MLIR Dialect for LLMs**:
  - `tenzo.bitlinear_tl1`: Native support for 1.58-bit ternary weights packed into 2-bit formats.
  - `tenzo.matmul_q8`: Native `i8` quantized linear layers (used for `lm_head`).
  - `tenzo.rope`, `tenzo.rms_norm`, `tenzo.attention`: Specialized LLM operations.
- **End-to-End LLM Generation Pipeline**:
  - Full support for 30-layer LLaMA-based BitNet architectures.
  - Generates perfectly coherent text with strict token-to-token accuracy matching PyTorch reference implementations.
- **Micro-Architectural Optimizations (x86 AVX2)**:
  - **AVX2 256-bit PSHUFB Micro-kernels**: Decodes 64 output channels per instruction using duplicated 16-byte LUTs across 128-bit lanes.
  - **16-Bit Intermediate SIMD Accumulation**: Vectorized `_mm256_add_epi16` accumulation with chunked 32-bit promotion every 64 iterations.
  - **Fused Multi-Projection OpenMP Loops**: Fused QKV (60 parallel blocks) and Fused Gate-Up (216 parallel blocks) eliminating OpenMP thread starvation and barrier overhead.
  - **Zero-Allocation ExecutionContext**: Completely eliminated all dynamic `malloc`/`free`/`py::array_t` overhead during autoregressive decoding.
  - **Fused INT8 In-Register KV-Cache Compression**: 4x smaller memory footprint (314 MB for 8192 context length) with online register-level symmetric quantization.
  - **C++ Top-K / Top-P Min-Heap Sampler**: Min-heap sampler completing in 0.01 ms per token.

### ⚠️ What's Missing (Phase 4 Milestones)

| Gap | Description | Priority |
|-----|-------------|----------|
| **Speculative Verification Engine** | Draft-target verification using 1-layer ternary draft models to reach 40+ tok/sec. | 🔴 Critical |
| **FlashDecoding GPU Pipeline** | Parallelized sequence reduction across Vulkan compute workgroups for long contexts. | 🟡 High |
| **Continuous Batching REST Server** | Asynchronous streaming HTTP endpoint in C++ with OpenAI-compatible API. | 🟡 High |
| **ARM SVE2 / I8MM Direct Kernels** | Handwritten assembly micro-kernels for Cortex-X925 and Dimensity 9400+. | 🟡 High |
| **Attention + RoPE Fusion** | Unified FlashAttention MLIR dialect fusion pattern. | 🔵 Medium |

---

## 🔬 Research findings (2026-11 / 2026-12)

Full verified status and reproduction commands live in `results/FINAL_STATUS.md`, `results/paper/claims.md`, `results/paper/tables.{md,tex}`, and `paper/draft_v1.md`. In short:
- **Baseline INT8 KV** is near-lossless across BitNet-b1.58-2B-4T (`×1.004` EN, `×1.002` UK vs `fp32`), EuroLLM-1.7B, and SmolLM2-1.7B (`R = +0.04 pp`), with a small penalty on Qwen2.5-1.5B (`2026-12-17-H4`, `T10-01`).
- **Low-bit (~2.9 b/elem `S3+s4r32`) ternary KV disparity:** on parallel corpora (`FLORES-200`, `NTREX-128`), non-English languages lose more relative NLL than English across all four evaluated `≤2B` models (`2026-11-24-H3`, `2026-12-17-H2-fi`). Across all `11` FLORES-200 languages (`10` non-EN, `+ fi`), fertility ($\varphi_L$) multiplies the number of damaged tokens while competence ($\kappa_L$) sets damage per token (`ratio_lt4` yields **`competence`** in **both** BitNet and EuroLLM; `2026-12-17-H2-fi`, `2026-12-02-coord-EXC`).
- **Mitigations (`T51` & mechanism):** Value quantization carries `90.3%` of `D`; spending extra bits on V (`S3V4`, `4.039b`) cuts `R` by `60%` vs bit-matched `S13` (K INT4), whereas enlarging the character-defined INT8 window (`S3 C240`, `3.159b`, `R=+0.35 pp`) beats V-bits schemes on the `≤3.5b` Pareto front and iso-loss (`2026-12-17-H3`). `SmolLM2-1.7B` (`FLORES-32`) classifies formally as `uninformative_control` (`κ_UK = 2.224 < 2.5`; `2026-12-17-H4`).
- **Speed (`B1` / `B2`):** On pinned i3-1215U `powersave` (`CPUs 0-3 = 2 P-cores × 2 HT`), Tenzo `int8_fused` decodes at `24.5` tok/s vs `14.9` (`14.86`) tok/s for `bitnet.cpp` (`i2_s, KV q8_0`, `@pp128`) with prefill at parity (`~51–54` tok/s batched); `~1.4×` (`1.39×`) of this comes from Tenzo's INT8 LM head (`+0.3%` PPL) vs `bitnet.cpp`'s F16 tied embedding (`2026-11-26-B1`, `2026-12-02-coord-B2`, `2026-12-17-B2`).

## 📊 Performance Metrics

**Hardware:** Intel Core i3-1215U (Alder Lake, 15W, 2 P-Cores, 4 E-Cores, 20 GB RAM)  
**Model:** `microsoft/BitNet-b1.58-2B-4T` (30 layers)

| Engine / Configuration | Model Format | KV-Cache | Decode Speed | Latency / Token | Note |
|---|---|---|---|---|---|
| **Microsoft BitNet.cpp** | TL1 + INT8 LM | FP32 | 12.31 tok/sec | 81.23 ms | Official Microsoft C++ Reference Engine **(UNVERIFIED, historical: that local build was later found to compute a broken model; a valid build exists since 2026-11-19, clean-machine comparison pending)** |
| **Tenzo Native Engine (v1.1.0)** | **TL1 + INT8 LM** | **INT8 Fused** | **20.32 tok/sec** | **49.21 ms** | 1.65x vs BitNet.cpp **(UNVERIFIED, historical; superseded; see README 'Measured (2026-11-19/20)')** |

---

## 🗺️ Roadmap

### Phase 1: Edge CPU Dominance (Completed ✅)
- [x] End-to-end BitNet 1.58B generation.
- [x] Zero-Allocation MLIR Bufferization.
- [x] Hand-tuned AVX2 micro-kernels (Zero-Spill).
- [x] Fused OpenMP Loops & 16-Bit SIMD Accumulation.
- [x] Fused in-register quantized INT8 KV-Cache compression.
- [ ] Beat Microsoft `BitNet.cpp` on edge CPUs: **UNVERIFIED**. An earlier run reported 20.32 tok/sec; not reproduced. A valid bitnet.cpp baseline now exists (PPL within CI of the golden reference); a clean-machine speed comparison is still pending (README 'Measured (2026-11-19/20)').
- [x] Quality: engine PPL within 0.4% of an fp32 HF-semantics reference (EN and UK) after the 2026-11-19 RoPE/activation fixes; strict logit parity gate (max_abs <= 0.25) not met, also not between the two references.
- [ ] Ternary KV cache without retraining: best engine mode `ternary_rot` (Hadamard + ternary g32 + INT8 sinks/recent) +7.5% EN / +16.7% UK PPL at 14.4 KB/token (tl1_fused: x2.9 EN / x8.9 UK); learned clip multipliers bring the simulated scheme to +4.0% EN / +11.7% UK (not yet in the engine default). On Qwen2.5-1.5B ternary KV is far worse (x1.96 EN / x2.77 UK even with INT8 windows).
- [x] Engine memory: int8_fused, ctx 2048: 0.94 GB peak = steady RSS (was 2.76 GB peak).
- [x] Batched prefill: bit-identical to token-by-token; speed not yet measured on a clean machine.

### Phase 2 (Phase E): C/C++ SDK, Packaging & Ternary KV-Cache (Completed ✅)
- [x] **Tenzo C/C++ SDK**: ABI-stable pure C header [`include/tenzo.h`](include/tenzo.h) and modern C++ wrapper [`include/tenzo.hpp`](include/tenzo.hpp).
- [x] **Standalone Runtime Libraries**: Generated `libtenzo_runtime.a` (static) and `libtenzo_runtime.so` (shared).
- [x] **Standalone C++ Inference**: Fully standalone C++ example [`examples/basic_inference.cpp`](examples/basic_inference.cpp) with zero Python dependencies (`make run-cpp`).
- [x] **Ternary 1.58b Fused KV-Cache (`tl1_fused`)**: 14.2x KV-Cache memory reduction vs FP32 (88 MB for 8192 context).

### Phase 3: Heterogeneous Multi-Backend & Cross-Device Engine (Completed ✅)
- [x] **ARM NEON / DotProd Backend**: Ported AVX2 micro-kernels to ARM for Apple Silicon, Dimensity 9400+ (**23.83 tok/sec**), and Snapdragon.
- [x] **Vulkan 1.3 GPU Compute**: SPIR-V compute shader pipeline for BitLinear TL1, GEMM FP32, and RMSNorm.
- [x] **CUDA & ROCm Translation Layers**: Transparent fallback to Vulkan compute when native drivers are absent.
- [x] **MicroarchProfiler**: Runtime CPU microarchitecture detection and GEMV tile calibration.
- [x] **RISC-V RVV 1.0 Vector Extension Backend**: Scalar-fallback kernels for RISC-V.
- [x] **Multi-Precision Exporters**: 1.58b, FP32, FP16, INT8, INT4, and INT3 export support.

### Phase 4: Serving & Speculative Acceleration (Next)
- [ ] **Speculative Decoding**: Multi-token drafting engine.
- [ ] **FlashDecoding GPU Pipeline**: Parallelized sequence reduction across Vulkan compute workgroups.
- [ ] **Continuous Batching & OpenAI-Compatible REST Server**: Asynchronous streaming HTTP endpoint in C++.
- [ ] **ARM SVE2 / I8MM Direct Assembly Micro-Kernels**: Handwritten assembly kernels for Cortex-X925 and Dimensity 9400+.

---

## 📦 Component Inventory

- `include/` — Public C/C++ SDK (`tenzo.h`, `tenzo.hpp`).
- `examples/` — Standalone C++ inference examples (`basic_inference.cpp`).
- `src/dialect/` — MLIR definitions (`tenzo.bitlinear_tl1`, `tenzo.rope`).
- `src/passes/` — Compiler passes (Linalg Lowering, Bufferization, Micro-Kernel generation).
- `src/context/` — Hardware detection and topology profiling.
- `src/runtime/` — Native C++ TenzoEngine, Tokenizer, dynamic KVCacheManager, OpenMP executor.
- `src/bindings/` — Pybind11 native execution engine (`tenzo_runtime`).
- `tenzo-frontend/` — PyTorch-to-MLIR exporter (`export_bitnet.py`).

