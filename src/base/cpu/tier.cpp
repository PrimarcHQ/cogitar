#include "cogitar/base/cpu.hpp"
#include "tier.hpp"

#include <cstring>
#include <optional>

namespace hx::cpu {

namespace {

bool equals(const char* left, const char* right) noexcept {
    return std::strcmp(left, right) == 0;
}

}  // namespace

u8 kernel_tier_rank(KernelTier tier) noexcept {
    using enum KernelTier;
    switch (tier) {
    case scalar:
        return 0;
#if defined(HX_CPU_X86)
    case sse4_2:
        return 1;
    case avx2:
        return 2;
    case avx512:
        return 3;
    case neon:
        return 0;
#elif defined(HX_CPU_ARM)
    case sse4_2:
    case avx2:
    case avx512:
        return 0;
    case neon:
        return 1;
#else
#error "Unknown CPU architecture."
#endif
    }
    return 0;
}

std::optional<KernelTier> parse_kernel_tier_name(const char* name) noexcept {
    if (name == nullptr || name[0] == '\0') return std::nullopt;
    using enum KernelTier;
    if (equals(name, "scalar")) return scalar;
    if (equals(name, "sse42") || equals(name, "sse4_2")) return sse4_2;
    if (equals(name, "avx2")) return avx2;
    if (equals(name, "avx512")) return avx512;
    if (equals(name, "neon")) return neon;
    return std::nullopt;
}

KernelTier clamp_kernel_tier(KernelTier requested, KernelTier best_available) noexcept {
    return kernel_tier_rank(requested) > kernel_tier_rank(best_available) ? best_available
                                                                             : requested;
}

bool kernel_tier_supported_on_host(KernelTier tier) noexcept {
#if defined(HX_SIMD_FORCE_SCALAR)
    if (tier != KernelTier::scalar) return false;
#endif
#if defined(HX_CPU_X86)
    if (tier == KernelTier::neon) return false;
#elif defined(HX_CPU_ARM)
    if (tier == KernelTier::sse4_2 || tier == KernelTier::avx2 || tier == KernelTier::avx512) {
        return false;
    }
#endif
    const KernelTier best = best_kernel_tier(features());
    return kernel_tier_rank(tier) <= kernel_tier_rank(best);
}

}  // namespace hx::cpu
