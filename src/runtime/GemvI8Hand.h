/**
 * @file GemvI8Hand.h
 * @brief Hand-written LM head: int8 rows times int8 activations (AVX2; on ARM through simd_arm_compat.h). `--kernels hand`.
 *
 * Its own header so that the engine, the kernel test and the kernel benchmark compile the same source.
 */
#pragma once

#include "simd_arm_compat.h"
#include <cstddef>
#include <cstdint>

namespace tenzo {

// Rows [v0, v1) of w [rows, h_dim]. x_exp holds x sign-extended to 16 bits, 16 values per vector, h_dim / 16 vectors.
inline void gemv_i8_rows(const int8_t* w_ptr, int v0, int v1, int h_dim, const int8_t* x_i8_ptr, const __m256i* x_exp_ptr, float s_x,
                         const float* scales_ptr, float* out) {
    const int num_vecs = h_dim / 16;
    for (int v = v0; v < v1; ++v) {
        const int8_t* row = w_ptr + static_cast<size_t>(v) * h_dim;
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        __m256i acc2 = _mm256_setzero_si256();
        __m256i acc3 = _mm256_setzero_si256();

        int j = 0;
        for (; j + 4 <= num_vecs; j += 4) {
            __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + j * 16));
            __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + (j + 1) * 16));
            __m128i b2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + (j + 2) * 16));
            __m128i b3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + (j + 3) * 16));

            acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(x_exp_ptr[j], _mm256_cvtepi8_epi16(b0)));
            acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(x_exp_ptr[j + 1], _mm256_cvtepi8_epi16(b1)));
            acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(x_exp_ptr[j + 2], _mm256_cvtepi8_epi16(b2)));
            acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(x_exp_ptr[j + 3], _mm256_cvtepi8_epi16(b3)));
        }

        __m256i total_acc = _mm256_add_epi32(_mm256_add_epi32(acc0, acc1), _mm256_add_epi32(acc2, acc3));
        alignas(32) int32_t tmp[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), total_acc);
        int32_t sum = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];

        for (int rem = j * 16; rem < h_dim; ++rem) {
            sum += static_cast<int32_t>(x_i8_ptr[rem]) * static_cast<int32_t>(row[rem]);
        }
        out[v] = static_cast<float>(sum) * (s_x * scales_ptr[v]);
    }
}

} // namespace tenzo
