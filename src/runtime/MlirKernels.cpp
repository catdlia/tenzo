#include "MlirKernels.h"

#if defined(__aarch64__) && defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif
#if defined(__x86_64__)
#include <cpuid.h>
#endif

namespace tenzo {

#define TENZO_DECLARE_GEMV(sym) \
    extern "C" void sym(const uint8_t*, const uint8_t*, int64_t, int64_t, int64_t, int64_t, int64_t, const int8_t*, const int8_t*, \
                        int64_t, int64_t, int64_t, int32_t, float, float*, float*, int64_t, int64_t, int64_t)
#define TENZO_DECLARE_GEMV_I8(sym) \
    extern "C" void sym(const int8_t*, const int8_t*, int64_t, int64_t, int64_t, int64_t, int64_t, const int8_t*, const int8_t*, \
                        int64_t, int64_t, int64_t, float, const float*, const float*, int64_t, int64_t, int64_t, float*, float*, \
                        int64_t, int64_t, int64_t)

#ifdef TENZO_KERNEL_AVXVNNI
TENZO_DECLARE_GEMV(tenzo_gemv_i2s_avxvnni);
TENZO_DECLARE_GEMV_I8(tenzo_gemv_i8_avxvnni);
static bool has_avxvnni() {
    unsigned a, b, c, d;
    return __builtin_cpu_supports("avx2") && __get_cpuid_count(7, 1, &a, &b, &c, &d) && (a & (1u << 4));
}
#endif
#ifdef TENZO_KERNEL_AVX2
TENZO_DECLARE_GEMV(tenzo_gemv_i2s_avx2);
TENZO_DECLARE_GEMV_I8(tenzo_gemv_i8_avx2);
#endif
#ifdef TENZO_KERNEL_AVX2_WIDEN
TENZO_DECLARE_GEMV(tenzo_gemv_i2s_avx2_widen);
TENZO_DECLARE_GEMV_I8(tenzo_gemv_i8_avx2_widen);
#endif
#ifdef TENZO_KERNEL_DOTPROD
TENZO_DECLARE_GEMV(tenzo_gemv_i2s_dotprod);
TENZO_DECLARE_GEMV_I8(tenzo_gemv_i8_dotprod);
static bool has_dotprod() { return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0; }
#endif
#ifdef TENZO_KERNEL_NEON
TENZO_DECLARE_GEMV(tenzo_gemv_i2s_neon);
TENZO_DECLARE_GEMV_I8(tenzo_gemv_i8_neon);
#endif

const std::vector<MlirKernelSet>& mlir_kernels() {
    static const std::vector<MlirKernelSet> kernels = {
#ifdef TENZO_KERNEL_AVXVNNI
        {"avxvnni", "tenzo_gemv_i2s_avxvnni", tenzo_gemv_i2s_avxvnni, "tenzo_gemv_i8_avxvnni", tenzo_gemv_i8_avxvnni,
         has_avxvnni},
#endif
#ifdef TENZO_KERNEL_AVX2
        {"avx2", "tenzo_gemv_i2s_avx2", tenzo_gemv_i2s_avx2, "tenzo_gemv_i8_avx2", tenzo_gemv_i8_avx2,
         [] { return __builtin_cpu_supports("avx2") != 0; }},
#endif
#ifdef TENZO_KERNEL_AVX2_WIDEN
        {"avx2_widen", "tenzo_gemv_i2s_avx2_widen", tenzo_gemv_i2s_avx2_widen, "tenzo_gemv_i8_avx2_widen", tenzo_gemv_i8_avx2_widen,
         [] { return __builtin_cpu_supports("avx2") != 0; }},
#endif
#ifdef TENZO_KERNEL_DOTPROD
        {"dotprod", "tenzo_gemv_i2s_dotprod", tenzo_gemv_i2s_dotprod, "tenzo_gemv_i8_dotprod", tenzo_gemv_i8_dotprod,
         has_dotprod},
#endif
#ifdef TENZO_KERNEL_NEON
        {"neon", "tenzo_gemv_i2s_neon", tenzo_gemv_i2s_neon, "tenzo_gemv_i8_neon", tenzo_gemv_i8_neon,
         [] { return true; }},
#endif
    };
    return kernels;
}

const MlirKernelSet* find_mlir_kernels(const std::string& target, std::string& why) {
    std::string built;
    for (const MlirKernelSet& k : mlir_kernels()) {
        built += std::string(built.empty() ? "" : ", ") + k.target;
        if (!target.empty() && target != k.target) continue;
        if (k.supported()) return &k;
        if (!target.empty()) { why = "this CPU cannot run the '" + target + "' kernel"; return nullptr; }
    }
    if (built.empty()) why = "this build contains no compiler-built kernels (needs MLIR at build time or -DTENZO_KERNEL_OBJ_DIR)";
    else why = (target.empty() ? "no supported kernel" : "no kernel '" + target + "'") + std::string(" (built: ") + built + ")";
    return nullptr;
}

} // namespace tenzo
