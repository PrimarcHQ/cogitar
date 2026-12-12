#pragma once

#include "batch.hpp"
#include "cogitar/math/transcendental.hpp"
#include "hx/test/test.hpp"

#include <array>
#include <cstdlib>
#include <string>
#include <vector>

namespace hx::test {

inline constexpr std::array all_tiers{cpu::KernelTier::scalar, cpu::KernelTier::sse4_2,
                                      cpu::KernelTier::avx2, cpu::KernelTier::avx512,
                                      cpu::KernelTier::neon};

inline const char* tier_label(cpu::KernelTier tier) {
    switch (tier) {
    case cpu::KernelTier::scalar:
        return "scalar";
    case cpu::KernelTier::sse4_2:
        return "sse42";
    case cpu::KernelTier::avx2:
        return "avx2";
    case cpu::KernelTier::avx512:
        return "avx512";
    case cpu::KernelTier::neon:
        return "neon";
    }
    return "?";
}

// A forced run exercises its own tier; an unforced run compares every tier this CPU reports at
// run time, so an emulator that reports AVX-512 runs that tier too.
inline std::vector<const math::detail::BatchKernels*> tiers_under_test() {
    std::vector<const math::detail::BatchKernels*> out;
    const char* forced = std::getenv("COGITAR_FORCE_TIER");
    std::string names;
    for (const auto tier : all_tiers) {
        if (forced != nullptr && forced[0] != '\0' && tier != math::batch_kernel_tier()) continue;
        if (const auto* kernels = math::detail::batch_kernels(tier)) {
            out.push_back(kernels);
            names += names.empty() ? "" : " ";
            names += tier_label(tier);
        }
    }
    MESSAGE("batch tiers: " << names);
    return out;
}

}
