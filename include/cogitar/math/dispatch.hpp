#pragma once

#include "cogitar/base/cpu.hpp"
#include "cogitar/base/config.hpp"
#include "cogitar/math/mat4x4.hpp"

#if defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR) && !defined(HX_COMPILER_MSVC)
#include "cogitar/math/detail/matrix_avx2.h"
#endif

#include <atomic>

namespace hx::math {

enum class Determinism : u8 { simulation, fast };

[[nodiscard]] cpu::KernelTier matrix_kernel_tier() noexcept;

namespace detail {
#if defined(HX_USE_NEON) && !defined(HX_SIMD_FORCE_SCALAR)
extern constinit std::atomic<bool> matrix_simulation_neon_selected;
Mat4x4 matrix_simulation_fallback(const Mat4x4&, const Mat4x4&) noexcept;
Mat4x4 matrix_neon_fused(const Mat4x4&, const Mat4x4&) noexcept;
#elif defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
extern constinit std::atomic<bool> matrix_avx2_selected;
Mat4x4 matrix_fast_dispatch(const Mat4x4&, const Mat4x4&) noexcept;
#endif
}  // namespace detail

// Simulation preserves scalar evaluation order without FMA. Bit-identical simulation therefore
// requires -ffp-contract=off on the translation unit; the libcogitar CMake target supplies it,
// and direct builds must pass the same flag because GCC defaults to -ffp-contract=fast for C++.
// Fast may fuse multiply-adds when the effective matrix kernel tier selects the fused path.
#if defined(HX_USE_NEON) && !defined(HX_SIMD_FORCE_SCALAR)
[[nodiscard]] HX_FORCE_INLINE Mat4x4 multiply_dispatched(
    const Mat4x4& a, const Mat4x4& b, Determinism mode = Determinism::simulation) noexcept {
    if (mode == Determinism::fast) {
        if (matrix_kernel_tier() == cpu::KernelTier::neon) {
            return detail::matrix_neon_fused(a, b);
        }
    } else if (detail::matrix_simulation_neon_selected.load(std::memory_order_relaxed)) [[likely]] {
        return a * b;
    }
    return detail::matrix_simulation_fallback(a, b);
}
#elif defined(HX_CPU_X86) && !defined(HX_SIMD_FORCE_SCALAR)
[[nodiscard]] HX_FORCE_INLINE Mat4x4 multiply_dispatched(
    const Mat4x4& a, const Mat4x4& b, Determinism mode = Determinism::simulation) noexcept {
    // Every tier's simulation kernel rounds exactly as operator* does, and a call through the
    // tier table costs as much as the product itself.
    if (mode == Determinism::simulation) [[likely]] {
        return a * b;
    }
#if !defined(HX_COMPILER_MSVC)
    // The first call resolves the tier, including any forced downgrade. AVX2 callers
    // can then inline the product instead of returning a matrix through two wrappers.
    if (detail::matrix_avx2_selected.load(std::memory_order_relaxed)) [[likely]] {
        Mat4x4 out;
        detail::matrix_avx2_fused(&out, &a, &b);
        return out;
    }
#endif
    return detail::matrix_fast_dispatch(a, b);
}
#else
[[nodiscard]] Mat4x4 multiply_dispatched(const Mat4x4& a, const Mat4x4& b,
                                         Determinism mode = Determinism::simulation) noexcept;
#endif

}
