// GemvI2SCheck.cpp - compiler-built I2_S GEMV (src/kernels/gemv_i2s.mlir) against its definition and the hand-written kernel.
//   gemv_i2s_check test                 exact comparison; exit code 1 on any difference or if no kernel was tested
//   gemv_i2s_check bench <out.csv> [n]  interleaved ABBA timing, one thread, n samples per shape and kernel (default 40)
#include "runtime/GemvI2SHand.h"
#include "runtime/MlirKernels.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace tenzo;

namespace {

// The definition from TenzoOps.td, one weight at a time.
void gemv_scalar(const uint8_t* w, int64_t rows, int64_t K, const int8_t* q, int32_t sum_q, float scale, int32_t* sums, float* out) {
    for (int64_t r = 0; r < rows; ++r) {
        int32_t acc = 0;
        for (int64_t k = 0; k < K; ++k) {
            const int64_t kb = k / 128, s = (k % 128) / 32, j = k % 32;
            acc += ((w[r * (K / 4) + kb * 32 + j] >> (2 * s)) & 3) * int32_t(q[k]);
        }
        sums[r] = acc - sum_q;
        const float f = static_cast<float>(sums[r]);
        out[r] = f * scale;
    }
}

struct Problem {
    int64_t rows, K;
    std::unique_ptr<uint8_t[]> w;   // exact size: an out-of-bounds read is visible to ASan/valgrind
    std::unique_ptr<int8_t[]> q;
    int32_t sum_q = 0;
    float scale = 1.0f;
    Problem(int64_t rows, int64_t K) : rows(rows), K(K), w(new uint8_t[rows * (K / 4)]), q(new int8_t[K]) {}
    void sum() { sum_q = 0; for (int64_t k = 0; k < K; ++k) sum_q += q[k]; }
};

enum Fill { RANDOM, MAX_POS, MAX_NEG, ALTERNATE, N_FILL };
const char* fill_name[N_FILL] = {"random", "u=2,q=127", "u=2,q=-128", "u=2,q=+-"};

Problem make(int64_t rows, int64_t K, Fill f, uint32_t seed) {
    Problem p(rows, K);
    std::mt19937 rng(seed);
    for (int64_t i = 0; i < rows * (K / 4); ++i) {
        uint8_t b = 0;
        for (int s = 0; s < 4; ++s) b |= uint8_t((f == RANDOM ? rng() % 3 : 2) << (2 * s));
        p.w[i] = b;
    }
    for (int64_t k = 0; k < K; ++k)
        p.q[k] = f == RANDOM ? int8_t(int(rng() % 256) - 128) : f == MAX_POS ? 127 : f == MAX_NEG ? -128 : (k & 1 ? -128 : 127);
    p.sum();
    if (f == RANDOM) p.scale = std::ldexp(1.0f + float(rng() % 1000) / 997.0f, -int(rng() % 20));
    return p;
}

int run_test() {
    int tested = 0, bad = 0, cases = 0;
    std::vector<const MlirKernelSet*> ks;
    for (const auto& k : mlir_kernels()) {
        if (k.supported()) ks.push_back(&k);
        else std::printf("SKIP %s: not supported by this CPU\n", k.gemv_i2s_symbol);
    }
    for (const MlirKernelSet* k : ks) {
        int k_bad = 0, k_cases = 0;
        long long ints = 0;
        for (int64_t K : {128, 256, 2048, 2176, 2560, 6912})
            for (int64_t rows : {1, 2, 3, 4, 5, 6, 7, 8, 9, 64})
                for (int f = 0; f < N_FILL; ++f)
                    for (uint32_t seed = 1; seed <= (f == RANDOM ? 5u : 1u); ++seed) {
                        Problem p = make(rows, K, Fill(f), seed * 1000003u + uint32_t(K * 31 + rows));
                        const float canary = -12345.5f;
                        std::vector<int32_t> si(rows);
                        std::vector<float> ref(rows), got(rows + 2, canary), hand(rows), gi(rows);
                        gemv_scalar(p.w.get(), rows, K, p.q.get(), p.sum_q, p.scale, si.data(), ref.data());
                        gemv_i2s_rows(p.w.get(), 0, rows, K, p.q.get(), p.sum_q, p.scale, hand.data());
                        call_gemv_i2s(k->gemv_i2s, p.w.get(), rows, K, p.q.get(), p.sum_q, p.scale, got.data() + 1);
                        // scale 1: every sum is below 2^24, so the float output is the integer sum itself
                        call_gemv_i2s(k->gemv_i2s, p.w.get(), rows, K, p.q.get(), p.sum_q, 1.0f, gi.data());
                        bool ok = got[0] == canary && got[rows + 1] == canary;
                        for (int64_t r = 0; r < rows; ++r) ok &= static_cast<int32_t>(gi[r]) == si[r];
                        ok &= !std::memcmp(got.data() + 1, ref.data(), rows * sizeof(float));    // 0 ULP
                        ok &= !std::memcmp(got.data() + 1, hand.data(), rows * sizeof(float));
                        ++k_cases; ints += rows;
                        if (!ok && k_bad++ < 5) std::printf("FAIL %s K=%lld rows=%lld %s seed=%u\n", k->gemv_i2s_symbol, (long long)K, (long long)rows, fill_name[f], seed);
                    }
        std::printf("%s %s: %d cases, %lld row sums, %d failures (vs scalar definition and hand kernel, 0 ULP)\n", k_bad ? "FAIL" : "PASS",
                    k->gemv_i2s_symbol, k_cases, ints, k_bad);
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
    struct Shape { int64_t rows, K; };
    for (Shape sh : {Shape{64, 2560}, Shape{64, 6912}, Shape{6912, 2560}}) {
        Problem p = make(sh.rows, sh.K, RANDOM, 7);
        std::vector<float> out(sh.rows);
        auto hand = [&] { gemv_i2s_rows(p.w.get(), 0, sh.rows, sh.K, p.q.get(), p.sum_q, p.scale, out.data()); };
        // repetitions per timed interval: about 1 ms of work
        const int reps = std::max<int64_t>(1, 40000000 / (sh.rows * sh.K));
        auto time = [&](auto&& fn) {
            const auto t0 = clk::now();
            for (int i = 0; i < reps; ++i) { fn(); asm volatile("" : : "r"(out.data()) : "memory"); }
            return std::chrono::duration<double, std::nano>(clk::now() - t0).count() / reps;
        };
        for (const auto& k : mlir_kernels()) {
            if (!k.supported()) continue;
            auto mlir = [&] { call_gemv_i2s(k.gemv_i2s, p.w.get(), sh.rows, sh.K, p.q.get(), p.sum_q, p.scale, out.data()); };
            for (int i = 0; i < 20; ++i) { time(hand); time(mlir); }   // warm-up: caches, frequency
            std::vector<double> ratio;
            for (int i = 0; i < n; ++i) {   // ABBA: linear drift inside a sample cancels
                const double a0 = time(hand), b0 = time(mlir), b1 = time(mlir), a1 = time(hand);
                std::fprintf(f, "%s,%lld,%lld,%d,%.1f,%.1f\n", k.target, (long long)sh.rows, (long long)sh.K, i, (a0 + a1) / 2, (b0 + b1) / 2);
                ratio.push_back((a0 + a1) / (b0 + b1));
            }
            std::sort(ratio.begin(), ratio.end());
            std::printf("%-11s %5lldx%-5lld n=%d hand/mlir time median %.3f IQR [%.3f, %.3f]\n", k.target, (long long)sh.rows, (long long)sh.K, n,
                        ratio[n / 2], ratio[n / 4], ratio[(3 * n) / 4]);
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
    std::fprintf(stderr, "usage: gemv_i2s_check test | bench <out.csv> [samples]\n");
    return 2;
}
