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
    // merge the two result halves in registers so the hot path writes directly to the destination.
#if defined(__AVX2__) && defined(__FMA__)
    __m256 lo, hi;
    if (detail::matrix_avx2_selected.load(std::memory_order_relaxed)) [[likely]] {
        const __m256 c0 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(&a.columns[0]));
        const __m256 c1 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(&a.columns[1]));
        const __m256 c2 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(&a.columns[2]));
        const __m256 c3 = _mm256_broadcast_ps(reinterpret_cast<const __m128*>(&a.columns[3]));
        lo = detail::matrix_avx2_fused_pair(c0, c1, c2, c3, _mm256_loadu_ps(&b.columns[0].x));
        hi = detail::matrix_avx2_fused_pair(c0, c1, c2, c3, _mm256_loadu_ps(&b.columns[2].x));
    } else {
        const Mat4x4 tmp = detail::matrix_fast_dispatch(a, b);
        lo = _mm256_loadu_ps(&tmp.columns[0].x);
        hi = _mm256_loadu_ps(&tmp.columns[2].x);
    }
    return Mat4x4{{HX_BIT_CAST(Vec4, _mm256_castps256_ps128(lo)),
                   HX_BIT_CAST(Vec4, _mm256_extractf128_ps(lo, 1)),
                   HX_BIT_CAST(Vec4, _mm256_castps256_ps128(hi)),
                   HX_BIT_CAST(Vec4, _mm256_extractf128_ps(hi, 1))}};
#else
    if (detail::matrix_avx2_selected.load(std::memory_order_relaxed)) [[likely]] {
        Mat4x4 out;
        detail::matrix_avx2_fused(&out, &a, &b);
        return out;
    }
    return detail::matrix_fast_dispatch(a, b);
#endif
#else
    return detail::matrix_fast_dispatch(a, b);
#endif
}
#else
[[nodiscard]] Mat4x4 multiply_dispatched(const Mat4x4& a, const Mat4x4& b,
                                         Determinism mode = Determinism::simulation) noexcept;
#endif

}
