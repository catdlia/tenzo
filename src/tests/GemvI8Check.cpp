// GemvI8Check.cpp - compiler-built LM head (tenzo.gemv_i8) against the scalar definition and the hand-written kernel.
//   gemv_i8_check test                  exact comparison
//   gemv_i8_check bench <out.csv> [n]   interleaved ABBA timing, one thread, n samples per shape and kernel (default 40)
#include "runtime/GemvI8Hand.h"
#include "runtime/MlirKernels.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace tenzo;

namespace {

enum Fill { RANDOM, POS_POS, NEG_NEG, POS_NEG, ALTERNATE, N_FILL };
const char* fill_name[N_FILL] = {"random", "w=127,a=127", "w=-127,a=-128", "w=127,a=-128", "w=+-127,a=-128/127"};

struct Problem {
    int64_t rows, K;
    std::unique_ptr<int8_t[]> w, q;   // exact size: an out-of-bounds read is visible to ASan/valgrind
    std::vector<float> row_scale;
    float act_scale = 1.0f;
    std::unique_ptr<__m256i[]> x_exp; // for the hand kernel, prepared by the engine once per token

    Problem(int64_t rows, int64_t K, Fill f, uint32_t seed) : rows(rows), K(K), w(new int8_t[rows * K]), q(new int8_t[K]), row_scale(rows) {
        std::mt19937 rng(seed);
        for (int64_t i = 0; i < rows * K; ++i)
            w[i] = f == RANDOM ? int8_t(int(rng() % 255) - 127) : f == NEG_NEG || (f == ALTERNATE && (i & 1)) ? -127 : 127;
        for (int64_t k = 0; k < K; ++k)
            q[k] = f == RANDOM ? int8_t(int(rng() % 256) - 128) : f == POS_POS || (f == ALTERNATE && !(k & 1)) ? 127 : -128;
        for (auto& s : row_scale) s = (1.0f + float(rng() % 1000) / 997.0f) / 512.0f;
        act_scale = (1.0f + float(rng() % 1000) / 991.0f) / 64.0f;
        x_exp.reset(new __m256i[K / 16]);
        for (int64_t j = 0; j < K / 16; ++j)
            x_exp[j] = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q.get() + j * 16)));
    }
    void hand(float* out) const { gemv_i8_rows(w.get(), 0, int(rows), int(K), q.get(), x_exp.get(), act_scale, row_scale.data(), out); }
    void mlir(GemvI8Fn fn, float* out) const { call_gemv_i8(fn, w.get(), rows, K, q.get(), act_scale, row_scale.data(), out); }
};

int run_test() {
    int tested = 0, bad = 0, cases = 0;
    for (const auto& k : mlir_kernels()) {
        if (!k.supported()) { std::printf("SKIP %s: not supported by this CPU\n", k.gemv_i8_symbol); continue; }
        int k_bad = 0, k_cases = 0;
        long long exact = 0, rounded = 0;
        for (int64_t K : {32, 64, 96, 1024, 2560})
            for (int64_t rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 64, 1024})
                for (int f = 0; f < N_FILL; ++f)
                    for (uint32_t seed = 1; seed <= (f == RANDOM && rows < 1024 ? 5u : 1u); ++seed) {
                        Problem p(rows, K, Fill(f), seed * 1000003u + uint32_t(K * 31 + rows));
                        const float canary = -12345.5f;
                        std::vector<float> got(rows + 2, canary), hand(rows), unit(rows);
                        p.mlir(k.gemv_i8, got.data() + 1);
                        p.hand(hand.data());
                        const std::vector<float> ones(rows, 1.0f);
                        call_gemv_i8(k.gemv_i8, p.w.get(), rows, K, p.q.get(), 1.0f, ones.data(), unit.data());
                        bool ok = got[0] == canary && got[rows + 1] == canary;
                        for (int64_t r = 0; r < rows; ++r) {
                            int32_t s = 0;
                            for (int64_t i = 0; i < K; ++i) s += int32_t(p.w[r * K + i]) * int32_t(p.q[i]);
                            // volatile: the order of the definition must survive -ffast-math
                            volatile float fs = static_cast<float>(s), sc = p.act_scale * p.row_scale[r], ref = fs * sc;
                            const float rf = ref, uf = fs;
                            ok &= !std::memcmp(&got[r + 1], &rf, 4) && !std::memcmp(&hand[r], &rf, 4) && !std::memcmp(&unit[r], &uf, 4);
                            if (s >= -(1 << 24) && s <= (1 << 24)) { ok &= static_cast<int32_t>(unit[r]) == s; ++exact; }
                            else ++rounded;
                        }
                        ++k_cases;
                        if (!ok && k_bad++ < 5) std::printf("FAIL %s K=%lld rows=%lld %s seed=%u\n", k.gemv_i8_symbol, (long long)K, (long long)rows, fill_name[f], seed);
                    }
        std::printf("%s %s: %d cases, %d failures (0 ULP vs scalar definition and hand kernel); %lld row sums compared as integers, %lld above 2^24 as float bits\n",
                    k_bad ? "FAIL" : "PASS", k.gemv_i8_symbol, k_cases, k_bad, exact, rounded);
        ++tested; bad += k_bad; cases += k_cases;
    }
    if (!tested) { std::printf("FAIL: no compiler-built kernel in this binary\n"); return 1; }
    std::printf("%s: %d kernels, %d cases, %d failures\n", bad ? "FAIL" : "PASS", tested, cases, bad);
    return bad ? 1 : 0;
}

int run_bench(const char* path, int n) {
    using clk = std::chrono::steady_clock;
    FILE* f = std::fopen(path, "w");
    if (!f) { std::perror(path); return 1; }
    std::fprintf(f, "kernel,rows,K,sample,hand_ns,mlir_ns\n");
    for (int64_t rows : {1024, 128256}) {   // the engine's block; the whole LM head of BitNet-2B-4T (328 MB, memory-bound)
        const Problem p(rows, 2560, RANDOM, 7);
        std::vector<float> out(rows);
        const int reps = rows == 1024 ? 10 : 1;
        auto time = [&](auto&& fn) {
            const auto t0 = clk::now();
            for (int i = 0; i < reps; ++i) { fn(); asm volatile("" : : "r"(out.data()) : "memory"); }
            return std::chrono::duration<double, std::nano>(clk::now() - t0).count() / reps;
        };
        auto hand = [&] { p.hand(out.data()); };
        for (const auto& k : mlir_kernels()) {
            if (!k.supported()) continue;
            auto mlir = [&] { p.mlir(k.gemv_i8, out.data()); };
            for (int i = 0; i < (rows == 1024 ? 20 : 3); ++i) { time(hand); time(mlir); }   // warm-up
            std::vector<double> ratio;
            for (int i = 0; i < n; ++i) {   // ABBA: linear drift inside a sample cancels
                const double a0 = time(hand), b0 = time(mlir), b1 = time(mlir), a1 = time(hand);
                std::fprintf(f, "%s,%lld,2560,%d,%.1f,%.1f\n", k.target, (long long)rows, i, (a0 + a1) / 2, (b0 + b1) / 2);
                ratio.push_back((a0 + a1) / (b0 + b1));
            }
            std::sort(ratio.begin(), ratio.end());
            std::printf("%-11s %6lldx2560 n=%d hand/mlir time median %.3f IQR [%.3f, %.3f]\n", k.target, (long long)rows, n, ratio[n / 2],
                        ratio[n / 4], ratio[(3 * n) / 4]);
        }
    }
    std::fclose(f);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "test";
    if (mode == "test") return run_test();
    if (mode == "bench" && argc > 2) return run_bench(argv[2], argc > 3 ? std::max(1, std::atoi(argv[3])) : 40);
    std::fprintf(stderr, "usage: gemv_i8_check test | bench <out.csv> [samples]\n");
    return 2;
}
