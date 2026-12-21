#pragma once
#include <string>
#include <vector>

namespace tenzo {

/// How a target adds products of weights and signed 8-bit activations into wider lanes. The rule names the instruction family;
/// each lowering picks the member that fits its weights (u8 for the ternary GEMV, s8 for the LM head).
enum class DotRule {
    Widen,    ///< plain vector IR: extend to 16 bits, multiply, add (any target with integer SIMD)
    Maddubs,  ///< x86 AVX2 vpmaddubsw: u8 x s8 pairs -> i16
    Dpbusd,   ///< x86 AVX-VNNI vpdpbusd: u8 x s8 quads -> i32
    Sdot,     ///< Arm DotProd sdot: s8 x s8 quads -> i32
};

/// Everything the ahead-of-time kernel compiler knows about a CPU. HardwareProfile::detect() describes the machine the
/// compiler runs on; this describes the machine the object file is for, so it also works for cross-compilation.
struct KernelTarget {
    std::string name;      ///< symbol suffix, e.g. "avx2" -> tenzo_gemv_i2s_avx2
    std::string triple;
    std::string cpu;
    std::string features;
    int vectorBits;
    int rows;              ///< rows of the GEMV micro-kernel (share the activation loads)
    DotRule dot;
};

const std::vector<KernelTarget> &getKernelTargets();
const KernelTarget *findKernelTarget(const std::string &name);

} // namespace tenzo
