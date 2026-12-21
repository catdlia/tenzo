#include "KernelTarget.h"

namespace tenzo {

const std::vector<KernelTarget> &getKernelTargets() {
    static const std::vector<KernelTarget> targets = {
        // name        triple                 cpu           features    bits rows dot
        {"avx2",       "x86_64-linux-gnu",    "haswell",    "",          256, 4, DotRule::Maddubs},
        {"avxvnni",    "x86_64-linux-gnu",    "haswell",    "+avxvnni",  256, 4, DotRule::Dpbusd},
        {"neon",       "aarch64-linux-gnu",   "cortex-a72", "",          128, 4, DotRule::Widen},
        {"dotprod",    "aarch64-linux-gnu",   "cortex-a76", "",          128, 4, DotRule::Sdot},
        // Ablation: AVX2 without the instruction rule (what target-neutral vector IR alone gives).
        {"avx2_widen", "x86_64-linux-gnu",    "haswell",    "",          256, 4, DotRule::Widen},
    };
    return targets;
}

const KernelTarget *findKernelTarget(const std::string &name) {
    for (const KernelTarget &t : getKernelTargets())
        if (t.name == name) return &t;
    return nullptr;
}

} // namespace tenzo
