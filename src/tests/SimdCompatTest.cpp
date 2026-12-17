#include "runtime/simd_arm_compat.h"
#include "runtime/Hadamard.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

template <typename T, size_t N>
bool check_arr_eq(const char* name, const std::array<T, N>& got, const std::array<T, N>& exp) {
    for (size_t i = 0; i < N; ++i) {
        if (got[i] != exp[i]) {
            std::cerr << "FAIL [" << name << "] lane=" << i
                      << " got=" << static_cast<long long>(got[i])
                      << " exp=" << static_cast<long long>(exp[i]) << "\n";
            ++g_failures;
            return false;
        }
    }
    return true;
}

template <size_t N>
bool check_f32_eq(const char* name, const std::array<float, N>& got, const std::array<float, N>& exp, float tol = 0.0f) {
    for (size_t i = 0; i < N; ++i) {
        bool ok = (tol == 0.0f)
            ? (std::memcmp(&got[i], &exp[i], sizeof(float)) == 0)
            : (std::abs(got[i] - exp[i]) <= tol);
        if (!ok) {
            std::cerr << "FAIL [" << name << "] lane=" << i
                      << " got=" << got[i] << " exp=" << exp[i] << "\n";
            ++g_failures;
            return false;
        }
    }
    return true;
}

inline __m256i load256i(const void* p) {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}
inline void store256i(void* p, __m256i v) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), v);
}
inline __m128i load128i(const void* p) {
    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
}
inline void store128i(void* p, __m128i v) {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v);
}

std::array<int16_t, 16> ref_maddubs_epi16(const std::array<uint8_t, 32>& a, const std::array<int8_t, 32>& b) {
    std::array<int16_t, 16> r{};
    for (int i = 0; i < 16; ++i) {
        int32_t s = static_cast<int32_t>(a[2 * i]) * static_cast<int32_t>(b[2 * i]) +
                    static_cast<int32_t>(a[2 * i + 1]) * static_cast<int32_t>(b[2 * i + 1]);
        s = std::clamp(s, -32768, 32767);
        r[i] = static_cast<int16_t>(s);
    }
    return r;
}

std::array<uint16_t, 16> ref_srl_epi16(const std::array<uint16_t, 16>& a, uint64_t count) {
    std::array<uint16_t, 16> r{};
    if (count >= 16) return r;
    for (int i = 0; i < 16; ++i) {
        r[i] = static_cast<uint16_t>(a[i] >> count);
    }
    return r;
}

std::array<uint32_t, 8> ref_cvtepu8_epi32(const std::array<uint8_t, 16>& a) {
    std::array<uint32_t, 8> r{};
    for (int i = 0; i < 8; ++i) r[i] = static_cast<uint32_t>(a[i]);
    return r;
}

std::array<float, 4> ref_movehl_ps(const std::array<float, 4>& a, const std::array<float, 4>& b) {
    return {b[2], b[3], a[2], a[3]};
}

std::array<float, 4> ref_add_ss(const std::array<float, 4>& a, const std::array<float, 4>& b) {
    return {a[0] + b[0], a[1], a[2], a[3]};
}

template <int imm8>
std::array<float, 4> ref_shuffle_ps(const std::array<float, 4>& a, const std::array<float, 4>& b) {
    return {a[(imm8 >> 0) & 3], a[(imm8 >> 2) & 3], b[(imm8 >> 4) & 3], b[(imm8 >> 6) & 3]};
}

template <int imm8>
std::array<float, 8> ref_shuffle256_ps(const std::array<float, 8>& a, const std::array<float, 8>& b) {
    return {
        a[(imm8 >> 0) & 3], a[(imm8 >> 2) & 3], b[(imm8 >> 4) & 3], b[(imm8 >> 6) & 3],
        a[4 + ((imm8 >> 0) & 3)], a[4 + ((imm8 >> 2) & 3)], b[4 + ((imm8 >> 4) & 3)], b[4 + ((imm8 >> 6) & 3)]
    };
}

template <int imm8>
std::array<int32_t, 4> ref_shuffle_epi32(const std::array<int32_t, 4>& a) {
    return {a[(imm8 >> 0) & 3], a[(imm8 >> 2) & 3], a[(imm8 >> 4) & 3], a[(imm8 >> 6) & 3]};
}

template <int imm8>
std::array<float, 8> ref_permute2f128_ps(const std::array<float, 8>& a, const std::array<float, 8>& b) {
    std::array<float, 8> r{};
    auto fill_half = [&](int sel, int dst_off) {
        if (sel & 0x8) {
            for (int i = 0; i < 4; ++i) r[dst_off + i] = 0.0f;
            return;
        }
        int src = sel & 3;
        const float* p = (src == 0) ? a.data() : (src == 1) ? (a.data() + 4) : (src == 2) ? b.data() : (b.data() + 4);
        for (int i = 0; i < 4; ++i) r[dst_off + i] = p[i];
    };
    fill_half(imm8 & 0xF, 0);
    fill_half((imm8 >> 4) & 0xF, 4);
    return r;
}

template <int imm8>
std::array<float, 8> ref_blend_ps(const std::array<float, 8>& a, const std::array<float, 8>& b) {
    std::array<float, 8> r{};
    for (int i = 0; i < 8; ++i) r[i] = ((imm8 >> i) & 1) ? b[i] : a[i];
    return r;
}

template <int imm8>
void check_shuffle_ps_imm(const std::array<float, 4>& a, const std::array<float, 4>& b,
                          const std::array<float, 8>& a8, const std::array<float, 8>& b8) {
    std::array<float, 4> got4{};
    _mm_storeu_ps(got4.data(), _mm_shuffle_ps(_mm_loadu_ps(a.data()), _mm_loadu_ps(b.data()), imm8));
    check_f32_eq("mm_shuffle_ps", got4, ref_shuffle_ps<imm8>(a, b));

    std::array<float, 8> got8{};
    _mm256_storeu_ps(got8.data(), _mm256_shuffle_ps(_mm256_loadu_ps(a8.data()), _mm256_loadu_ps(b8.data()), imm8));
    check_f32_eq("mm256_shuffle_ps", got8, ref_shuffle256_ps<imm8>(a8, b8));
}

template <int imm8>
void check_shuffle_epi32_imm(const std::array<int32_t, 4>& a) {
    std::array<int32_t, 4> got{};
    store128i(got.data(), _mm_shuffle_epi32(load128i(a.data()), imm8));
    check_arr_eq("mm_shuffle_epi32", got, ref_shuffle_epi32<imm8>(a));
}

template <int imm8>
void check_permute2f128_imm(const std::array<float, 8>& a, const std::array<float, 8>& b) {
    std::array<float, 8> got{};
    _mm256_storeu_ps(got.data(), _mm256_permute2f128_ps(_mm256_loadu_ps(a.data()), _mm256_loadu_ps(b.data()), imm8));
    check_f32_eq("mm256_permute2f128_ps", got, ref_permute2f128_ps<imm8>(a, b));
}

template <int imm8>
void check_blend_ps_imm(const std::array<float, 8>& a, const std::array<float, 8>& b) {
    std::array<float, 8> got{};
    _mm256_storeu_ps(got.data(), _mm256_blend_ps(_mm256_loadu_ps(a.data()), _mm256_loadu_ps(b.data()), imm8));
    check_f32_eq("mm256_blend_ps", got, ref_blend_ps<imm8>(a, b));
}

void scalar_fwht128(std::vector<float>& x) {
    for (int step = 1; step < 128; step <<= 1) {
        for (int i = 0; i < 128; i += 2 * step) {
            for (int j = 0; j < step; ++j) {
                float u = x[i + j];
                float v = x[i + j + step];
                x[i + j] = u + v;
                x[i + j + step] = u - v;
            }
        }
    }
}

} // namespace

int main() {
    std::mt19937 rng(0);
    std::uniform_int_distribution<int> dist_u8(0, 255);
    std::uniform_int_distribution<int> dist_s8(-128, 127);
    std::uniform_int_distribution<int> dist_u16(0, 65535);
    std::uniform_int_distribution<int32_t> dist_i32(-1000000, 1000000);
    std::uniform_real_distribution<float> dist_f32(-10.0f, 10.0f);

    // 1. Explicit edge cases for _mm256_maddubs_epi16
    {
        std::array<uint8_t, 32> a{};
        std::array<int8_t, 32> b{};
        a.fill(255);
        for (int i = 0; i < 32; ++i) b[i] = 127;
        // Adjacent pairs: (255,255)*(127,127) -> +32767; (255,255)*(-128,-128) -> -32768; mixed pairs
        b[2] = -128; b[3] = -128;
        b[4] = 127;  b[5] = -128;
        b[6] = -128; b[7] = 127;
        a[8] = 128;  a[9] = 128;  b[8] = -128; b[9] = -128;
        a[10] = 0;   a[11] = 255; b[10] = -128; b[11] = 127;
        // Upper 128-bit lane edge cases too
        b[16] = 127; b[17] = 127;
        b[18] = -128; b[19] = -128;
        b[20] = 127; b[21] = -128;
        std::array<int16_t, 16> got{};
        store256i(got.data(), _mm256_maddubs_epi16(load256i(a.data()), load256i(b.data())));
        check_arr_eq("maddubs_edge", got, ref_maddubs_epi16(a, b));
    }

    // 2. Explicit edge cases for _mm256_srl_epi16
    {
        std::array<uint16_t, 16> a = {
            0x0000, 0x0001, 0x000F, 0x00FF, 0x7FFF, 0x8000, 0x8001, 0xFFFF,
            0x1234, 0xABCD, 0x0010, 0x0100, 0x4000, 0xF0F0, 0x5555, 0xAAAA
        };
        const uint64_t counts[] = {0, 1, 2, 4, 6, 15, 16, 17, 64, 256, 1ULL << 32};
        for (uint64_t c : counts) {
            std::array<uint64_t, 2> cnt = {c, 0x123456789ABCDEF0ULL}; // upper 64 bits nonzero, must be ignored
            std::array<uint16_t, 16> got{};
            store256i(got.data(), _mm256_srl_epi16(load256i(a.data()), load128i(cnt.data())));
            check_arr_eq("srl_epi16_edge", got, ref_srl_epi16(a, c));
        }
    }

    // 3. Explicit edge cases for _mm256_cvtepu8_epi32
    {
        std::array<uint8_t, 16> a = {0, 1, 127, 128, 254, 255, 42, 200, 99, 88, 77, 66, 55, 44, 33, 22};
        std::array<uint32_t, 8> got{};
        store256i(got.data(), _mm256_cvtepu8_epi32(load128i(a.data())));
        check_arr_eq("cvtepu8_epi32_edge", got, ref_cvtepu8_epi32(a));
    }

    // 4. Explicit edge cases for _mm_shuffle_epi8 & _mm256_shuffle_epi8 (bits 4..6 ignored when bit 7 = 0)
    {
        std::array<uint8_t, 32> lut{}, idx{}, got{};
        for (int i = 0; i < 32; ++i) lut[i] = static_cast<uint8_t>(10 + i);
        for (int i = 0; i < 32; ++i) idx[i] = static_cast<uint8_t>((i % 2 == 0) ? (0x10 + (i & 15)) : (0x80 + i));
        idx[3] = 0x7F; // positive with bits 4..6 set -> lane 15
        idx[5] = 0xFF; // negative -> 0
        std::array<uint8_t, 32> exp{};
        for (int l = 0; l < 2; ++l) {
            for (int i = 0; i < 16; ++i) {
                uint8_t b = idx[l * 16 + i];
                exp[l * 16 + i] = (b & 0x80) ? 0 : lut[l * 16 + (b & 0x0F)];
            }
        }
        store256i(got.data(), _mm256_shuffle_epi8(load256i(lut.data()), load256i(idx.data())));
        check_arr_eq("mm256_shuffle_epi8_edge", got, exp);
        std::array<uint8_t, 16> got16{}, exp16{};
        for (int i = 0; i < 16; ++i) exp16[i] = exp[i];
        store128i(got16.data(), _mm_shuffle_epi8(load128i(lut.data()), load128i(idx.data())));
        check_arr_eq("mm_shuffle_epi8_edge", got16, exp16);
    }

    // 5. Randomized tests (256 iterations, seed 0)
    for (int iter = 0; iter < 256; ++iter) {
        std::array<uint8_t, 32> u8a{};
        std::array<int8_t, 32> s8b{};
        std::array<uint16_t, 16> u16a{};
        for (int i = 0; i < 32; ++i) {
            u8a[i] = static_cast<uint8_t>(dist_u8(rng));
            s8b[i] = static_cast<int8_t>(dist_s8(rng));
        }
        for (int i = 0; i < 16; ++i) u16a[i] = static_cast<uint16_t>(dist_u16(rng));

        std::array<int16_t, 16> got_mad{};
        store256i(got_mad.data(), _mm256_maddubs_epi16(load256i(u8a.data()), load256i(s8b.data())));
        check_arr_eq("maddubs_rand", got_mad, ref_maddubs_epi16(u8a, s8b));

        uint64_t c = static_cast<uint64_t>(iter % 20);
        std::array<uint64_t, 2> cnt = {c, static_cast<uint64_t>(dist_u16(rng))};
        std::array<uint16_t, 16> got_srl{};
        store256i(got_srl.data(), _mm256_srl_epi16(load256i(u16a.data()), load128i(cnt.data())));
        check_arr_eq("srl_rand", got_srl, ref_srl_epi16(u16a, c));

        std::array<uint8_t, 16> u8lo{};
        for (int i = 0; i < 16; ++i) u8lo[i] = u8a[i];
        std::array<uint32_t, 8> got_cvt{};
        store256i(got_cvt.data(), _mm256_cvtepu8_epi32(load128i(u8lo.data())));
        check_arr_eq("cvtepu8_rand", got_cvt, ref_cvtepu8_epi32(u8lo));

        std::array<float, 4> fa{}, fb{};
        std::array<float, 8> fa8{}, fb8{};
        std::array<int32_t, 4> ia{};
        for (int i = 0; i < 4; ++i) {
            fa[i] = dist_f32(rng);
            fb[i] = dist_f32(rng);
            ia[i] = dist_i32(rng);
        }
        for (int i = 0; i < 8; ++i) {
            fa8[i] = dist_f32(rng);
            fb8[i] = dist_f32(rng);
        }

        // castps256_ps128 / extractf128_ps
        std::array<float, 4> g4{}, e4{};
        __m256 va8 = _mm256_loadu_ps(fa8.data());
        _mm_storeu_ps(g4.data(), _mm256_castps256_ps128(va8));
        e4 = {fa8[0], fa8[1], fa8[2], fa8[3]};
        check_f32_eq("castps256_ps128", g4, e4);
        _mm_storeu_ps(g4.data(), _mm256_extractf128_ps(va8, 0));
        check_f32_eq("extractf128_ps_0", g4, e4);
        _mm_storeu_ps(g4.data(), _mm256_extractf128_ps(va8, 1));
        e4 = {fa8[4], fa8[5], fa8[6], fa8[7]};
        check_f32_eq("extractf128_ps_1", g4, e4);

        // movehl_ps & add_ss
        _mm_storeu_ps(g4.data(), _mm_movehl_ps(_mm_loadu_ps(fa.data()), _mm_loadu_ps(fb.data())));
        check_f32_eq("movehl_ps", g4, ref_movehl_ps(fa, fb));
        _mm_storeu_ps(g4.data(), _mm_add_ss(_mm_loadu_ps(fa.data()), _mm_loadu_ps(fb.data())));
        check_f32_eq("add_ss", g4, ref_add_ss(fa, fb));

        // shuffle_ps & 256_shuffle_ps (including _MM_SHUFFLE macros used by Hadamard.h)
        check_shuffle_ps_imm<_MM_SHUFFLE(1, 0, 1, 0)>(fa, fb, fa8, fb8);
        check_shuffle_ps_imm<_MM_SHUFFLE(3, 2, 3, 2)>(fa, fb, fa8, fb8);
        check_shuffle_ps_imm<_MM_SHUFFLE(2, 2, 0, 0)>(fa, fb, fa8, fb8);
        check_shuffle_ps_imm<_MM_SHUFFLE(3, 3, 1, 1)>(fa, fb, fa8, fb8);
        check_shuffle_ps_imm<1>(fa, fb, fa8, fb8);
        check_shuffle_ps_imm<0xE4>(fa, fb, fa8, fb8);
        check_shuffle_ps_imm<0x1B>(fa, fb, fa8, fb8);

        // shuffle_epi32
        check_shuffle_epi32_imm<0x4E>(ia);
        check_shuffle_epi32_imm<0xB1>(ia);
        check_shuffle_epi32_imm<0x1B>(ia);
        check_shuffle_epi32_imm<0x00>(ia);
        check_shuffle_epi32_imm<0xFF>(ia);

        // permute2f128_ps
        check_permute2f128_imm<0x00>(fa8, fb8);
        check_permute2f128_imm<0x11>(fa8, fb8);
        check_permute2f128_imm<0x20>(fa8, fb8);
        check_permute2f128_imm<0x31>(fa8, fb8);
        check_permute2f128_imm<0x03>(fa8, fb8);
        check_permute2f128_imm<0x81>(fa8, fb8);
        check_permute2f128_imm<0x18>(fa8, fb8);
        check_permute2f128_imm<0x88>(fa8, fb8);

        // blend_ps
        check_blend_ps_imm<0xF0>(fa8, fb8);
        check_blend_ps_imm<0xCC>(fa8, fb8);
        check_blend_ps_imm<0xAA>(fa8, fb8);
        check_blend_ps_imm<0x00>(fa8, fb8);
        check_blend_ps_imm<0xFF>(fa8, fb8);
        check_blend_ps_imm<0x5A>(fa8, fb8);
    }

    // 6. Hadamard rotate / unrotate vs scalar reference
    for (int iter = 0; iter < 16; ++iter) {
        std::vector<float> x(tenzo::hadamard::D), y_got(tenzo::hadamard::D), x_got(tenzo::hadamard::D);
        for (int i = 0; i < tenzo::hadamard::D; ++i) x[i] = dist_f32(rng);

        std::vector<float> y_ref = x;
        scalar_fwht128(y_ref);
        const float inv = 1.0f / std::sqrt(128.0f);
        for (int i = 0; i < tenzo::hadamard::D; ++i) y_ref[i] *= tenzo::kHadamardSigns128[i] * inv;

        tenzo::hadamard::rotate(x.data(), y_got.data());
        for (int i = 0; i < tenzo::hadamard::D; ++i) {
            if (std::abs(y_got[i] - y_ref[i]) > 1e-5f) {
                std::cerr << "FAIL [hadamard::rotate] idx=" << i << " got=" << y_got[i] << " exp=" << y_ref[i] << "\n";
                ++g_failures;
                break;
            }
        }
        tenzo::hadamard::unrotate(y_got.data(), x_got.data());
        for (int i = 0; i < tenzo::hadamard::D; ++i) {
            if (std::abs(x_got[i] - x[i]) > 1e-5f) {
                std::cerr << "FAIL [hadamard::unrotate] idx=" << i << " got=" << x_got[i] << " exp=" << x[i] << "\n";
                ++g_failures;
                break;
            }
        }
    }

    if (g_failures > 0) {
        std::cerr << "SimdCompatTest: FAILED (" << g_failures << " failures)\n";
        return 1;
    }
    std::cout << "SimdCompatTest: ALL PASSED\n";
    return 0;
}
