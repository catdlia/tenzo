# ⚡ Tenzo Compiler & AI Inference Engine

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v1.1.0--beta-green.svg)](https://github.com/catdlia/tenzo/releases)
[![Build Status](https://img.shields.io/badge/Build-Hybrid_Remote_%2B_Local_Docker-brightgreen.svg)](#hybrid-build-environment)
[![Target Arch](https://img.shields.io/badge/Targets-x86__64_AVX2_%7C_ARM_NEON_%7C_Vulkan_%7C_CUDA_%7C_ROCm_%7C_RISC--V_RVV-orange.svg)](#hardware-support)

> **Research project: an MLIR compiler and a separate C++ inference engine for low-bit language models. The model that runs end to end is BitNet b1.58 2B-4T.**

> **The engine does not use the compiler yet.** The idea of Tenzo is one kernel description compiled for different hardware. Today `tenzo-inference` runs hand-written AVX2 kernels (on ARM, the same code through an intrinsics translation header) and reads `model.mlir` only for weight offsets and scales. The MLIR dialect and passes run through the JIT in tests and in the Python module. All speeds below are speeds of the hand-written kernels.

---

## 💡 Why Tenzo?

Modern quantized LLMs (1-bit, 3-bit, 4-bit) require specialized memory representations and micro-kernels that standard general-purpose compilers (XLA, PyTorch Inductor) cannot efficiently represent or vectorize. Proprietary runtimes (TensorRT-LLM, CoreML, OpenVINO) lock developers into single-vendor ecosystems.

**Tenzo** works towards this with:
1. **Quantization formats:** MLIR dialect operations and kernels for **BitNet 1.58b (TL1)**, **GGUF (Q4_0 / Q8_0)**, **AutoGPTQ**, **AutoAWQ**, **ExLlamaV2 (EXL2)**, **INT4**, and **INT3**. Only BitNet has been tested end to end; see the status table below.
2. **Preallocated execution buffers:** The decode loop is pure C++ with preallocated buffers. It is not fully allocation-free: paged attention, for example, allocates a score vector.
3. **Measured speed on two CPUs:** see [Measured speed](#measured-speed).
4. **Several backends in the source tree:** x86_64 AVX2 and ARM64 NEON are measured (below). RISC-V, Vulkan, CUDA and ROCm code paths exist but have no verified end-to-end result.

---

<a id="measured-speed"></a>
## 📊 Measured speed

BitNet-b1.58-2B-4T, 4 threads, prompt 128 tokens + 128 generated, INT8 KV cache, median of 5 runs. Tenzo uses its I2_S ternary kernel; on the Raspberry Pi its older lookup-table kernel is faster (4.03 tok/s).

**These numbers belong to the research branch [`agent2/2026-12-17-rpi4`](https://github.com/catdlia/tenzo/tree/agent2/2026-12-17-rpi4), not to `master`.** The engine in `master` lacks two fixes made there: the RoPE base (`master` uses 10000, the model needs 500000) and 8-bit activations (`master` quantizes to ±31 levels, the model needs ±127). Its output quality is therefore wrong, and its speed has not been measured under controlled conditions.

| Machine | Engine | Prefill, tok/s | Decode, tok/s | Source |
|:--|:--|--:|--:|:--|
| Intel Core i3-1215U, CPUs 0–3 | Tenzo | 36.9 | 24.5 | [speed.md](https://github.com/catdlia/tenzo/blob/agent2/2026-12-17-rpi4/results/2026-11-26_agent2/B1/speed.md), [CSV](https://github.com/catdlia/tenzo/blob/agent2/2026-12-17-rpi4/results/2026-11-26_agent2/B1/speed_summary.csv) |
| Intel Core i3-1215U, CPUs 0–3 | bitnet.cpp (`i2_s`) | 53.9 | 14.9 | same |
| Raspberry Pi 4B (Cortex-A72) | Tenzo | 5.02 | 3.51 | [speed.md](https://github.com/catdlia/tenzo/blob/agent2/2026-12-17-rpi4/results/2026-12-17_rpi4/B1/speed.md), [CSV](https://github.com/catdlia/tenzo/blob/agent2/2026-12-17-rpi4/results/2026-12-17_rpi4/B1/speed_summary.csv) |
| Raspberry Pi 4B (Cortex-A72) | bitnet.cpp (`i2_s`) | 14.5 | 3.22 | same |

How to read the comparison:
- The two engines do not read the same number of bytes. Tenzo stores the LM head in INT8, the released bitnet.cpp model in F16: 0.85 against 1.18 GB per token. By calculation this explains about 1.4× of the 1.65× decode ratio on the laptop. The remaining 1.2× is runtime or kernels; there is no equal-bytes measurement on the laptop.
- With an INT8 embedding in bitnet.cpp as well, bitnet.cpp is **faster** on the Raspberry Pi: 4.14 against 3.51 tok/s ([equal-bytes control](https://github.com/catdlia/tenzo/blob/agent2/2026-12-17-rpi4/results/2026-12-17_rpi4/B2_q8_v2/b2_q8_summary.md)).
- Prefill in this table is token by token in Tenzo and batched in bitnet.cpp. Batched prefill in the research branch reaches 54.2 tok/s on the laptop (same source).

**Withdrawn claims.** Earlier versions of this page reported 20.32 tok/s and "1.65× faster than BitNet.cpp". There are no raw logs for that run, and the bitnet.cpp build used in it was later found to compute a broken model. The 14.01 tok/s (Docker) and 23.83 tok/s (Galaxy Tab S11) figures have no logs either. Please do not cite any of them. The 1.65× ratio in the table above is a new measurement against a working bitnet.cpp build; the match with the old figure is a coincidence, and bytes per token explain most of it.

---

## 📦 Supported Models & Quantization Formats

| Format / Scheme | Bit Width | Description | Status |
| :--- | :--- | :--- | :--- |
| **BitNet TL1** | **1.58-bit** | Ternary weights $\{-1, 0, 1\}$ with dual-element 4-bit LUT packing | ⚠️ Runs end to end. Output of `master` is wrong (see [Measured speed](#measured-speed)); in the research branch perplexity on 16 English WikiText-2 windows is within 0.4% of an fp32 reference (confidence interval up to 0.7%) ([source](https://github.com/catdlia/tenzo/blob/agent2/2026-12-17-rpi4/results/2026-11-19_overnight/ppl_kv_v2.md)) |
| **GGUF (llama.cpp)** | **4-bit / 8-bit** | Block quantization (`Q4_0`, `Q8_0`) with FP16 scale factors | ⚠️ Unverified: no end-to-end test |
| **AutoGPTQ** | **4-bit** | Groupwise symmetric/asymmetric quantization with `qzeros` | ⚠️ Unverified: no end-to-end test |
| **AutoAWQ** | **4-bit** | Activation-aware column-interleaved salient channel packing | ⚠️ Unverified: no end-to-end test |
| **ExLlamaV2 (EXL2)**| **2.0–8.0 bpw**| Variable bitrate group dispatch with multi-rate masks | ⚠️ Unverified: no end-to-end test |
| **INT4 / INT3** | **3-bit / 4-bit** | Dense symmetric integer packing for ultra-low memory footprints | ⚠️ Unverified: no end-to-end test |

---

## 🏗️ Compiler Architecture

This is the compiler's design, not the path that `tenzo-inference` takes (see the note at the top).

```text
               Hugging Face / GGUF / Safetensors Weights
                                   │
                         tenzo-frontend Exporters
                                   │
              tenzo.bitlinear_* / tenzo.rmsnorm / tenzo.attention
                                   │
                          Tenzo-to-Linalg Pass
                                   │
                  Bufferization (MemRef)                
                                   │
                    Vectorization (vector.contract)
                                   │
            ┌──────────────────────┴──────────────────────┐
            ▼                                             ▼
       LLVM Dialect                                 SPIR-V Dialect
   (x86 AVX2 / ARM NEON)                        (Vulkan 1.3 Compute)
            │                                             │
      Native Machine Code                           Compute Shaders
            │                                             │
      ┌─────┴─────┐                          ┌────────────┴────────────┐
      ▼           ▼                          ▼            ▼            ▼
   x86_64     ARM NEON                   Vulkan       CUDA TL       ROCm TL
  AVX2/VNNI  DotProd/SVE2             (native)    (translation)  (translation)
```

For complete architectural details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/QUANTIZATION.md](docs/QUANTIZATION.md).

---

## 🚀 Quick Start

### 1. Build the Project
```bash
# Build C++ Standalone SDK and Inference Binaries
make build-sdk
```

### 2. Interactive CLI Console
Launch the unified Tenzo AI console:
```bash
python3 scripts/tenzo_cli.py chat
```

Inside the console, use interactive slash commands:
- `/models` or `/list`: Show all available local models and formats.
- `/pull <hf_repo>`: Download and compile a model from Hugging Face.
- `/load <model_alias>`: Switch active model on the fly.
- `/kv <popcount_fused|tl1_fused|int8_fused|fp32>`: Switch KV-cache quantization mode.
- `/device <cpu|gpu|vulkan|cuda|rocm>`: Select execution backend.
- `/stats`: Display live memory and execution telemetry.
- `Ctrl+C`: Gracefully stop token generation or exit cleanly.

### 3. Running Single-Shot Inference
```bash
python3 scripts/tenzo_cli.py run -p "Explain quantum computing in three sentences:" -n 64
```

### 4. Hardware Diagnostics
Run the comprehensive hardware verification suite:
```bash
make diag
# or directly:
docker compose run --rm dev /app/cmake-build-debug/tenzo-diag /app/models/bitnet-1.58b
```

---

## 📱 Mobile & Edge Devices (ARM / Android / Termux)

The runtime can be built on Android with **Termux** or the NDK. There is no verified speed or quality result for a phone or tablet. Hardware the code targets:
- **Snapdragon 778G / 8 Gen 3 (Adreno GPU + ARM NEON):** NEON. `sdot`/`udot` support is detected, but no kernel uses it.
- **MediaTek Dimensity 9400+ (Immortalis-G925 GPU + Cortex-X925):** NEON. SVE2 and I8MM are detected, but no kernel uses them.

### Quick Mobile Setup
```bash
# In Termux:
pkg update && pkg install -y git clang cmake ninja make python vulkan-loader-generic
git clone https://github.com/catdlia/tenzo.git && cd tenzo
cmake -B build-termux -G Ninja -DCMAKE_BUILD_TYPE=Release -DTENZO_STANDALONE_RUNTIME=ON
ninja -C build-termux tenzo-inference tenzo-diag
```

See [docs/MOBILE_ARM_VULKAN.md](docs/MOBILE_ARM_VULKAN.md) for detailed mobile setup.

---

## 🔧 Heterogeneous Backend Architecture

Tenzo v1.1.0-beta introduces a multi-backend runtime HAL:

| Backend | Detection | Fallback | Operators |
|:--------|:----------|:---------|:----------|
| **x86_64 AVX2** (measured) | Native | — | BitLinear TL1, GEMM, RMSNorm, Attention |
| **ARM NEON** (measured on Cortex-A72; DotProd, SVE2 and I8MM are detected but no kernel uses them) | Native | — | BitLinear TL1, GEMM, RMSNorm, Attention |
| **RISC-V RVV** (unverified) | `riscv_vector.h` | Scalar emulation | BitLinear TL1, GEMV, RMSNorm |
| **Vulkan Compute** (unverified) | `libvulkan.so` | — | BitLinear TL1, GEMM FP32, RMSNorm |
| **CUDA** (unverified) | `libcuda.so.1` | Vulkan Translation Layer | BitLinear TL1, GEMM FP32, RMSNorm |
| **ROCm** (unverified) | `libamdhip64.so` | Vulkan Translation Layer | BitLinear TL1, GEMM FP32, RMSNorm |

The `MicroarchProfiler` automatically detects all available backends and SIMD capabilities at startup.

---

## 📚 Documentation & Deep Dives

- [Compiler Architecture](docs/ARCHITECTURE.md)
- [Quantization Matrix & Bit-Packing](docs/QUANTIZATION.md)
- [Vertical Scaling Research](docs/VERTICAL_SCALING_RESEARCH.md)
- [Mobile & Vulkan Guide](docs/MOBILE_ARM_VULKAN.md)
- [Project Roadmap](docs/ROADMAP.md)
- [Changelog](CHANGELOG.md)
- [Contributing Guide](CONTRIBUTING.md)
- [Code of Conduct](CODE_OF_CONDUCT.md)
- [Security Policy](SECURITY.md)

---

## 📄 License

Tenzo is released under the [Apache 2.0 License](LICENSE).
