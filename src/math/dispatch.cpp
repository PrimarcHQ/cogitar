#include "cogitar/math/dispatch.hpp"

#if defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
#include "matrix_x86.h"

#include <atomic>
#include <type_traits>
#endif

#include <cstdlib>

namespace hx::math {
namespace detail {

using MatrixKernel = Mat4x4 (*)(const Mat4x4&, const Mat4x4&) noexcept;

#if defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
constinit std::atomic<bool> matrix_avx2_selected{false};

template <CogitarMatrixKernel kernel>
Mat4x4 matrix_x86(const Mat4x4& a, const Mat4x4& b) noexcept {
    static_assert(std::is_trivially_copyable_v<Mat4x4> && sizeof(Mat4x4) == 16 * sizeof(float));
    Mat4x4 out;
    kernel(&out, &a, &b);
    return out;
}
#elif defined(HX_USE_NEON)
constinit std::atomic<bool> matrix_simulation_neon_selected{false};

Mat4x4 matrix_neon(const Mat4x4& a, const Mat4x4& b) noexcept {
    return a * b;
}
#endif

std::optional<cpu::KernelTier> forced_kernel_tier() noexcept {
    static const auto parsed = [] {
        const char* value = std::getenv("COGITAR_FORCE_TIER");
        return cpu::parse_kernel_tier_name(value);
    }();
    return parsed;
}

cpu::KernelTier effective_kernel_tier() noexcept {
    const cpu::FeatureSet detected = cpu::features();
    const cpu::KernelTier best = cpu::best_kernel_tier(detected);
    if (const auto forced = forced_kernel_tier()) {
        return cpu::clamp_kernel_tier(*forced, best);
    }
    return best;
}

struct Dispatch {
    cpu::KernelTier tier;
#if !defined(HX_CPU_X86) || defined(HX_SIMD_FORCE_SCALAR)
    // x86 simulation products never come through this table: every tier would round alike.
    MatrixKernel simulation;
#endif
    MatrixKernel fast;
};

const Dispatch& matrix_dispatch() noexcept {
    static const Dispatch selected = [] {
        using enum cpu::KernelTier;
#if defined(HX_SIMD_FORCE_SCALAR)
        return Dispatch{scalar, matrix_multiply_unfused, matrix_multiply_unfused};
#else
        switch (effective_kernel_tier()) {
#if defined(HX_CPU_X86)
        case avx512:
            return Dispatch{avx512, matrix_x86<cogitar_matrix_v4_fused>};
        case avx2:
            matrix_avx2_selected.store(true, std::memory_order_relaxed);
            return Dispatch{avx2, matrix_x86<cogitar_matrix_v3_fused>};
        case sse4_2:
            return Dispatch{sse4_2, matrix_x86<cogitar_matrix_v2>};
#elif defined(HX_USE_NEON)
        case neon:
            // The inline kernel has no state to publish alongside the resolved tier.
            matrix_simulation_neon_selected.store(true, std::memory_order_relaxed);
            return Dispatch{neon, matrix_neon, matrix_neon_fused};
#endif
        default:
#if defined(HX_CPU_X86)
            return Dispatch{scalar, matrix_multiply_unfused};
#else
            return Dispatch{scalar, matrix_multiply_unfused, matrix_multiply_unfused};
#endif
        }
#endif
    }();
    return selected;
}

#if defined(HX_USE_NEON)
Mat4x4 matrix_simulation_fallback(const Mat4x4& a, const Mat4x4& b) noexcept {
    return matrix_dispatch().simulation(a, b);
}
#endif

}  // namespace detail

cpu::KernelTier matrix_kernel_tier() noexcept {
    return detail::matrix_dispatch().tier;
}

#if defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
namespace detail {

Mat4x4 matrix_fast_dispatch(const Mat4x4& a, const Mat4x4& b) noexcept {
    return matrix_dispatch().fast(a, b);
}

}  // namespace detail
#elif !defined(HX_USE_NEON) || defined(HX_SIMD_FORCE_SCALAR)
Mat4x4 multiply_dispatched(const Mat4x4& a, const Mat4x4& b, Determinism mode) noexcept {
    const auto& selected = detail::matrix_dispatch();
    return (mode == Determinism::fast ? selected.fast : selected.simulation)(a, b);
}
#endif

}
