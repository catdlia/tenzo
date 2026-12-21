/**
 * @file MlirKernels.h
 * @brief Kernels built ahead of time by tenzo-kernelc from src/kernels/ (one .mlir, one object file per target).
 *
 * The objects are plain machine code: no LLVM/MLIR at run time. TENZO_KERNEL_<NAME> is defined by CMake for every object
 * that was linked in; a target that is missing or not supported by the CPU is reported, never replaced silently.
 */
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tenzo {

// Calling convention of func.func @tenzo_gemv_i2s: each memref is passed as (allocated, aligned, offset, sizes.., strides..).
using GemvI2SFn = void (*)(const uint8_t*, const uint8_t*, int64_t, int64_t, int64_t, int64_t, int64_t,  // weights [rows, K/4]
                           const int8_t*, const int8_t*, int64_t, int64_t, int64_t,                      // act [K]
                           int32_t, float,                                                               // act_sum, scale
                           float*, float*, int64_t, int64_t, int64_t);                                   // out [rows]

// func.func @tenzo_gemv_i8 (LM head).
using GemvI8Fn = void (*)(const int8_t*, const int8_t*, int64_t, int64_t, int64_t, int64_t, int64_t,       // weights [rows, K]
                          const int8_t*, const int8_t*, int64_t, int64_t, int64_t,                         // act [K]
                          float,                                                                           // act_scale
                          const float*, const float*, int64_t, int64_t, int64_t,                           // row_scale [rows]
                          float*, float*, int64_t, int64_t, int64_t);                                      // out [rows]

/// The kernels of one target.
struct MlirKernelSet {
    const char* target;
    const char* gemv_i2s_symbol;
    GemvI2SFn gemv_i2s;
    const char* gemv_i8_symbol;
    GemvI8Fn gemv_i8;
    bool (*supported)();
};

/// Targets linked into this binary, best first.
const std::vector<MlirKernelSet>& mlir_kernels();
/// target == "" picks the best supported variant. Returns nullptr and fills `why` if there is none.
const MlirKernelSet* find_mlir_kernels(const std::string& target, std::string& why);

inline void call_gemv_i2s(GemvI2SFn fn, const uint8_t* w, int64_t rows, int64_t K, const int8_t* q, int32_t sum_q, float scale, float* out) {
    fn(w, w, 0, rows, K / 4, K / 4, 1, q, q, 0, K, 1, sum_q, scale, out, out, 0, rows, 1);
}

// K must be a multiple of 32, weights must not contain -128 (see tenzo.gemv_i8).
inline void call_gemv_i8(GemvI8Fn fn, const int8_t* w, int64_t rows, int64_t K, const int8_t* q, float act_scale, const float* row_scale,
                         float* out) {
    fn(w, w, 0, rows, K, K, 1, q, q, 0, K, 1, act_scale, row_scale, row_scale, 0, rows, 1, out, out, 0, rows, 1);
}

} // namespace tenzo
