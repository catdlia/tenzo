/**
 * @file KernelProf.h
 * @brief Opt-in wall-time breakdown of the CPU decode path by kernel (TENZO_KPROF=1).
 *
 * Marks are taken by the calling thread between the parallel regions, so a section is the wall time of its OpenMP region
 * including load imbalance and the barrier. Off (default): one predictable branch per mark, no effect on results.
 * Counters are cleared by engine reset(), so after --bench-pp/--bench-tg they cover the reported run only.
 */
#pragma once

#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace tenzo {

class KernelProf {
public:
    enum Sec { GEMV_QKV, GEMV_OUT, GEMV_FFN, GEMV_DOWN, ACT_QUANT, ATTENTION, RMSNORM, ELEMENTWISE, EMBED, LM_HEAD, SAMPLER, N_SEC };

    KernelProf() { const char* e = std::getenv("TENZO_KPROF"); on_ = e && *e && *e != '0'; }
    ~KernelProf() { report(); }
    void reset() { for (int p = 0; p < 2; ++p) for (int i = 0; i < N_SEC; ++i) { ns_[p][i] = 0; calls_[p][i] = 0; } }
    void phase(int p) { phase_ = p; }   // 0 = prefill, 1 = decode
    void start() { if (on_) t_ = clk::now(); }
    void mark(Sec s) {
        if (!on_) return;
        const auto n = clk::now();
        ns_[phase_][s] += std::chrono::duration_cast<std::chrono::nanoseconds>(n - t_).count();
        ++calls_[phase_][s];
        t_ = n;
    }
    void report() const {
        if (!on_) return;
        static const char* names[N_SEC] = {"gemv_qkv", "gemv_out", "gemv_gate_up", "gemv_down", "act_quant", "attention",
                                           "rmsnorm", "elementwise", "embedding", "lm_head_i8", "sampler"};
        for (int p = 0; p < 2; ++p) {
            for (int i = 0; i < N_SEC; ++i)
                if (calls_[p][i])
                    std::printf("KPROF,%s,%s,%lld,%lld\n", p ? "decode" : "prefill", names[i], (long long)calls_[p][i], (long long)ns_[p][i]);
        }
    }

private:
    using clk = std::chrono::steady_clock;
    bool on_ = false;
    int phase_ = 0;
    clk::time_point t_{};
    long long ns_[2][N_SEC] = {};
    long long calls_[2][N_SEC] = {};
};

} // namespace tenzo
