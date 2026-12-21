/**
 * @file GemvI2SHand.h
 * @brief Hand-written I2_S ternary GEMV (AVX2; on ARM through simd_arm_compat.h). `--kernels hand`, the default.
 *
 * Its own header so that the engine, the kernel test and the kernel benchmark compile the same source.
 */
#pragma once

#include "simd_arm_compat.h"
#include <cstddef>
#include <cstdint>

namespace tenzo {
namespace {

// Rows [row0, row0 + nrows) of an I2_S matrix with K inputs (K % 128 == 0); 4 rows share the activation loads.
inline void gemv_i2s_rows(const uint8_t* __restrict__ w, int64_t row0, int64_t nrows, int64_t K,
                          const int8_t* __restrict__ q, int32_t sum_q, float scale, float* __restrict__ out) {
    if (nrows <= 0 || nrows > (1LL << 30) || K <= 0 || row0 < 0) return;
    const size_t kb_n = static_cast<size_t>(K / 128);
    const size_t row_bytes = static_cast<size_t>(K / 4);
    const size_t n_rows = static_cast<size_t>(nrows);
    const uint8_t* w_base = w + static_cast<size_t>(row0) * row_bytes;
    const __m256i m3 = _mm256_set1_epi8(0x03);
    const __m256i ones = _mm256_set1_epi16(1);
    auto hsum = [](__m256i v) {
        __m128i x = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0x4E));
        x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0xB1));
        return _mm_cvtsi128_si32(x);
    };
    auto block = [&](const uint8_t* wr, size_t kb, __m256i q0, __m256i q1, __m256i q2, __m256i q3) {
        __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wr + kb * 32));
        __m256i u0 = _mm256_and_si256(b, m3);
        __m256i u1 = _mm256_and_si256(_mm256_srli_epi16(b, 2), m3);
        __m256i u2 = _mm256_and_si256(_mm256_srli_epi16(b, 4), m3);
        __m256i u3 = _mm256_and_si256(_mm256_srli_epi16(b, 6), m3);
        // |u*q| <= 254, pair sums <= 508, four of them <= 2032: no int16 saturation
        __m256i p = _mm256_add_epi16(_mm256_add_epi16(_mm256_maddubs_epi16(u0, q0), _mm256_maddubs_epi16(u1, q1)),
                                     _mm256_add_epi16(_mm256_maddubs_epi16(u2, q2), _mm256_maddubs_epi16(u3, q3)));
        return _mm256_madd_epi16(p, ones);
    };
    size_t r = 0;
    const size_t n4 = n_rows & ~size_t(3);
    for (; r < n4; r += 4) {
        const uint8_t* w0 = w_base + r * row_bytes;
        const uint8_t* w1 = w0 + row_bytes;
        const uint8_t* w2 = w1 + row_bytes;
        const uint8_t* w3 = w2 + row_bytes;
        __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        for (size_t kb = 0; kb < kb_n; ++kb) {
            const int8_t* qb = q + kb * 128;
            __m256i q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb));
            __m256i q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb + 32));
            __m256i q2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb + 64));
            __m256i q3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb + 96));
            a0 = _mm256_add_epi32(a0, block(w0, kb, q0, q1, q2, q3));
            a1 = _mm256_add_epi32(a1, block(w1, kb, q0, q1, q2, q3));
            a2 = _mm256_add_epi32(a2, block(w2, kb, q0, q1, q2, q3));
            a3 = _mm256_add_epi32(a3, block(w3, kb, q0, q1, q2, q3));
        }
        out[r + 0] = static_cast<float>(hsum(a0) - sum_q) * scale;
        out[r + 1] = static_cast<float>(hsum(a1) - sum_q) * scale;
        out[r + 2] = static_cast<float>(hsum(a2) - sum_q) * scale;
        out[r + 3] = static_cast<float>(hsum(a3) - sum_q) * scale;
    }
    for (size_t t = 0; t < 3 && r < n_rows; ++t, ++r) {
        const uint8_t* wr = w_base + r * row_bytes;
        __m256i a = _mm256_setzero_si256();
        for (size_t kb = 0; kb < kb_n; ++kb) {
            const int8_t* qb = q + kb * 128;
            a = _mm256_add_epi32(a, block(wr, kb, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb)),
                                          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb + 32)),
                                          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb + 64)),
                                          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb + 96))));
        }
        out[r] = static_cast<float>(hsum(a) - sum_q) * scale;
    }
}

} // namespace
} // namespace tenzo
